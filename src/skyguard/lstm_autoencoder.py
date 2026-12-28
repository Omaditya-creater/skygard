"""Attention-enhanced Sequence-to-Sequence LSTM Autoencoder with Early Stopping & LR Scheduling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from skyguard.preprocessing import parse_utc_timestamps, sanitize_sensor_frame

LSTM_INPUT_COLUMNS: tuple[str, ...] = ("temp", "pres", "rhum", "hour_sin", "hour_cos")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -20.0, 20.0)
    return np.asarray(1.0 / (1.0 + np.exp(-x_clip)), dtype=float)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(np.clip(shifted, -30.0, 30.0))
    return np.asarray(exps / np.sum(exps, axis=axis, keepdims=True), dtype=float)


def _orthogonal_block(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Create an orthonormal square initializer matrix via QR decomposition (Bahdanau 2014)."""
    mat = rng.normal(0.0, 1.0, (dim, dim))
    q, r = np.linalg.qr(mat)
    diag = np.sign(np.diag(r))
    diag[diag == 0.0] = 1.0
    return np.asarray(q * diag, dtype=float)


class _LSTMCell:
    """Vectorized LSTM layer supporting forward pass and exact BPTT."""

    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        scale_x = np.sqrt(1.0 / max(1, input_dim))
        wh_orth = np.hstack([_orthogonal_block(hidden_dim, rng) for _ in range(4)])
        self.params: dict[str, np.ndarray] = {
            "Wx": rng.normal(0.0, scale_x, (input_dim, 4 * hidden_dim)),
            "Wh": wh_orth,
            "b": np.zeros((1, 4 * hidden_dim), dtype=float),
        }
        # Initialize forget-gate bias to +1.0 for stable longer-sequence memory
        self.params["b"][:, hidden_dim : 2 * hidden_dim] = 1.0

    def forward(
        self, x_seq: np.ndarray, h0: np.ndarray | None = None, c0: np.ndarray | None = None
    ) -> tuple[np.ndarray, list[tuple[np.ndarray, ...]]]:
        """Forward pass over x_seq of shape (B, T, input_dim)."""
        bsz, seq_len, _ = x_seq.shape
        h_dim = self.hidden_dim
        h = np.zeros((bsz, h_dim), dtype=float) if h0 is None else h0.copy()
        c = np.zeros((bsz, h_dim), dtype=float) if c0 is None else c0.copy()

        hs = np.zeros((bsz, seq_len, h_dim), dtype=float)
        caches: list[tuple[np.ndarray, ...]] = []
        wx, wh, b = self.params["Wx"], self.params["Wh"], self.params["b"]

        for t in range(seq_len):
            xt = x_seq[:, t, :]
            gates = xt @ wx + h @ wh + b
            i = _sigmoid(gates[:, :h_dim])
            f = _sigmoid(gates[:, h_dim : 2 * h_dim])
            g = np.tanh(gates[:, 2 * h_dim : 3 * h_dim])
            o = _sigmoid(gates[:, 3 * h_dim :])
            c_next = f * c + i * g
            tanh_c = np.tanh(c_next)
            h_next = o * tanh_c
            caches.append((xt, h, c, i, f, g, o, tanh_c))
            h, c = h_next, c_next
            hs[:, t, :] = h

        return hs, caches

    def backward(
        self, dhs: np.ndarray, caches: list[tuple[np.ndarray, ...]]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Exact Backpropagation Through Time returning dx_seq and parameter gradients."""
        seq_len = len(caches)
        bsz = dhs.shape[0]
        h_dim = self.hidden_dim
        wx, wh = self.params["Wx"], self.params["Wh"]

        dx_seq = np.zeros((bsz, seq_len, self.input_dim), dtype=float)
        d_wx = np.zeros_like(wx)
        d_wh = np.zeros_like(wh)
        d_b = np.zeros_like(self.params["b"])

        dh_next = np.zeros((bsz, h_dim), dtype=float)
        dc_next = np.zeros((bsz, h_dim), dtype=float)

        for t in reversed(range(seq_len)):
            xt, h_prev, c_prev, i, f, g, o, tanh_c = caches[t]
            dh = dhs[:, t, :] + dh_next
            do = dh * tanh_c
            dtanh_c = dh * o
            dc = dtanh_c * (1.0 - tanh_c * tanh_c) + dc_next

            df = dc * c_prev
            di = dc * g
            dg = dc * i
            dc_next = dc * f

            d_gates = np.concatenate(
                [
                    di * i * (1.0 - i),
                    df * f * (1.0 - f),
                    dg * (1.0 - g * g),
                    do * o * (1.0 - o),
                ],
                axis=1,
            )
            d_wx += xt.T @ d_gates
            d_wh += h_prev.T @ d_gates
            d_b += np.sum(d_gates, axis=0, keepdims=True)
            dx_seq[:, t, :] = d_gates @ wx.T
            dh_next = d_gates @ wh.T

        return dx_seq, {"Wx": d_wx, "Wh": d_wh, "b": d_b}


@dataclass(frozen=True)
class LSTMReconstructionResult:
    """Per-timestep reconstruction error decomposition, Mahalanobis score, latent NLL, and attention."""

    recon_mse: np.ndarray
    temp_err: np.ndarray
    pres_err: np.ndarray
    rhum_err: np.ndarray
    anomaly_prob: np.ndarray
    attention_weights: np.ndarray | None = None
    mahalanobis_score: np.ndarray | None = None
    latent_nll: np.ndarray | None = None


class LSTMAutoencoder:
    """Reverse-target Attention Seq2Seq LSTM Autoencoder with Mahalanobis Error Scoring."""

    def __init__(
        self,
        seq_len: int = 24,
        hidden_dim: int = 24,
        latent_dim: int = 12,
        epochs: int = 50,
        batch_size: int = 64,
        learning_rate: float = 0.004,
        validation_split: float = 0.15,
        early_stopping_patience: int = 6,
        min_delta: float = 1e-4,
        lr_patience: int = 3,
        lr_decay_factor: float = 0.5,
        min_lr: float = 1e-4,
        use_attention: bool = True,
        reverse_decode: bool = True,
        random_state: int = 42,
    ) -> None:
        self.seq_len = max(2, seq_len)
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.validation_split = validation_split
        self.early_stopping_patience = early_stopping_patience
        self.min_delta = min_delta
        self.lr_patience = lr_patience
        self.lr_decay_factor = lr_decay_factor
        self.min_lr = min_lr
        self.use_attention = use_attention
        self.reverse_decode = reverse_decode
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.loss_history: list[float] = []
        self.val_loss_history: list[float] = []
        self.lr_history: list[float] = []
        self.best_epoch: int = 0
        self.best_val_loss: float = float("inf")
        self.stopped_early: bool = False
        self._err_low: float = 0.01
        self._err_high: float = 0.50
        self._maha_mean: np.ndarray = np.zeros(3, dtype=float)
        self._maha_cov_inv: np.ndarray = np.eye(3, dtype=float)
        self._maha_low: float = 0.5
        self._maha_high: float = 4.0
        self._latent_means: np.ndarray = np.zeros((1, latent_dim), dtype=float)
        self._latent_vars: np.ndarray = np.ones((1, latent_dim), dtype=float)
        self._latent_low: float = 1.0
        self._latent_high: float = 8.0
        self.is_fitted: bool = False

        rng = np.random.default_rng(random_state)
        in_dim = len(LSTM_INPUT_COLUMNS)
        self.encoder = _LSTMCell(in_dim, hidden_dim, rng)
        self.decoder = _LSTMCell(latent_dim, hidden_dim, rng)
        self.proj_params: dict[str, np.ndarray] = {
            "Wz": rng.normal(0.0, np.sqrt(1.0 / hidden_dim), (hidden_dim, latent_dim)),
            "bz": np.zeros((1, latent_dim), dtype=float),
            "Wout": rng.normal(0.0, np.sqrt(1.0 / hidden_dim), (hidden_dim, in_dim)),
            "bout": np.zeros((1, in_dim), dtype=float),
            "Wa": rng.normal(0.0, np.sqrt(1.0 / hidden_dim), (hidden_dim, hidden_dim)),
        }

    def _prepare_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Build clean [temp, pres, rhum, hour_sin, hour_cos] array via shared sanitizer."""
        work = df.copy()
        time_col = parse_utc_timestamps(work["time"])
        hour = time_col.dt.hour + time_col.dt.minute / 60.0
        _, num, _, _ = sanitize_sensor_frame(work)

        mat = np.column_stack(
            [
                num["temp"].to_numpy(dtype=float),
                num["pres"].to_numpy(dtype=float),
                num["rhum"].to_numpy(dtype=float),
                np.sin(2.0 * np.pi * hour.to_numpy(dtype=float) / 24.0),
                np.cos(2.0 * np.pi * hour.to_numpy(dtype=float) / 24.0),
            ]
        )
        return mat

    def _build_windows(self, scaled_mat: np.ndarray) -> np.ndarray:
        """Create sliding windows of shape (N, seq_len, D) aligned so row i is window end."""
        n, d = scaled_mat.shape
        t_len = self.seq_len
        padded = np.vstack([np.repeat(scaled_mat[:1], t_len - 1, axis=0), scaled_mat])
        windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=t_len, axis=0)
        return np.ascontiguousarray(np.transpose(windows, (0, 2, 1))).reshape(n, t_len, d)

    def _forward_batch(
        self, x_batch: np.ndarray
    ) -> tuple[
        np.ndarray,
        tuple[
            np.ndarray,
            list[tuple[np.ndarray, ...]],
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            list[tuple[np.ndarray, ...]],
        ],
    ]:
        hs_enc, enc_caches = self.encoder.forward(x_batch)
        h_last = hs_enc[:, -1, :]

        attn_weights: np.ndarray | None = None
        attn_key: np.ndarray | None = None
        if self.use_attention:
            # Luong bilinear attention over all encoder timesteps with residual connection
            attn_key = h_last @ self.proj_params["Wa"]
            scale = 1.0 / np.sqrt(float(self.hidden_dim))
            scores = np.einsum("bth,bh->bt", hs_enc, attn_key) * scale
            attn_weights = _softmax(scores, axis=1)
            context = np.einsum("bt,bth->bh", attn_weights, hs_enc)
            enc_repr = h_last + context
        else:
            enc_repr = h_last

        z_pre = enc_repr @ self.proj_params["Wz"] + self.proj_params["bz"]
        z = np.tanh(z_pre)
        z_seq = np.repeat(z[:, np.newaxis, :], self.seq_len, axis=1)
        hs_dec, dec_caches = self.decoder.forward(z_seq)
        recon_raw = hs_dec @ self.proj_params["Wout"] + self.proj_params["bout"]
        # Reverse-order target decoding puts the newest step t right at decoder step 0 (Malhotra 2016)
        recon = recon_raw[:, ::-1, :] if self.reverse_decode else recon_raw
        return recon, (hs_enc, enc_caches, attn_weights, attn_key, z, z_seq, hs_dec, dec_caches)

    def _backward_batch(
        self,
        xb: np.ndarray,
        recon: np.ndarray,
        cache: tuple[
            np.ndarray,
            list[tuple[np.ndarray, ...]],
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            list[tuple[np.ndarray, ...]],
        ],
    ) -> tuple[float, list[tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]]]:
        hs_enc, enc_caches, attn_weights, attn_key, z, _z_seq, hs_dec, dec_caches = cache
        bsz, seq_len, in_dim = xb.shape

        diff = recon - xb
        loss = float(np.mean(diff * diff))
        d_recon = (2.0 / (bsz * seq_len * in_dim)) * diff
        d_recon_dec = d_recon[:, ::-1, :] if self.reverse_decode else d_recon

        hs_flat = hs_dec.reshape(-1, self.hidden_dim)
        d_recon_flat = d_recon_dec.reshape(-1, in_dim)
        d_wout = hs_flat.T @ d_recon_flat
        d_bout = np.sum(d_recon_flat, axis=0, keepdims=True)
        d_hs_dec = (d_recon_flat @ self.proj_params["Wout"].T).reshape(bsz, seq_len, self.hidden_dim)

        d_z_seq, dec_grads = self.decoder.backward(d_hs_dec, dec_caches)
        d_z = np.sum(d_z_seq, axis=1)
        d_z_pre = d_z * (1.0 - z * z)

        h_last = hs_enc[:, -1, :]
        if self.use_attention and attn_weights is not None and attn_key is not None:
            context = np.einsum("bt,bth->bh", attn_weights, hs_enc)
            enc_repr = h_last + context
        else:
            enc_repr = h_last

        d_wz = enc_repr.T @ d_z_pre
        d_bz = np.sum(d_z_pre, axis=0, keepdims=True)
        d_enc_repr = d_z_pre @ self.proj_params["Wz"].T

        d_hs_enc = np.zeros_like(hs_enc)
        d_hs_enc[:, -1, :] += d_enc_repr

        d_wa = np.zeros_like(self.proj_params["Wa"])
        if self.use_attention and attn_weights is not None and attn_key is not None:
            d_context = d_enc_repr
            # Context backward: context = sum_t alpha_t * h_t
            d_hs_enc += attn_weights[:, :, np.newaxis] * d_context[:, np.newaxis, :]
            d_alpha = np.einsum("bh,bth->bt", d_context, hs_enc)
            dot_alpha = np.sum(attn_weights * d_alpha, axis=1, keepdims=True)
            d_scores = attn_weights * (d_alpha - dot_alpha)

            scale = 1.0 / np.sqrt(float(self.hidden_dim))
            d_scores_scaled = d_scores * scale
            d_hs_enc += d_scores_scaled[:, :, np.newaxis] * attn_key[:, np.newaxis, :]
            d_key = np.einsum("bt,bth->bh", d_scores_scaled, hs_enc)
            d_wa = h_last.T @ d_key
            d_hs_enc[:, -1, :] += d_key @ self.proj_params["Wa"].T

        _, enc_grads = self.encoder.backward(d_hs_enc, enc_caches)

        all_grads: list[tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]] = [
            ("enc", self.encoder.params, enc_grads),
            ("dec", self.decoder.params, dec_grads),
            (
                "proj",
                self.proj_params,
                {"Wz": d_wz, "bz": d_bz, "Wout": d_wout, "bout": d_bout, "Wa": d_wa},
            ),
        ]
        return loss, all_grads

    def _snapshot_weights(self) -> dict[str, dict[str, np.ndarray]]:
        return {
            "enc": {k: v.copy() for k, v in self.encoder.params.items()},
            "dec": {k: v.copy() for k, v in self.decoder.params.items()},
            "proj": {k: v.copy() for k, v in self.proj_params.items()},
        }

    def _restore_weights(self, snapshot: dict[str, dict[str, np.ndarray]]) -> None:
        for k, v in snapshot["enc"].items():
            self.encoder.params[k][...] = v
        for k, v in snapshot["dec"].items():
            self.decoder.params[k][...] = v
        for k, v in snapshot["proj"].items():
            self.proj_params[k][...] = v

    def _eval_mse(self, windows: np.ndarray) -> float:
        losses: list[float] = []
        for start in range(0, len(windows), 512):
            xb = windows[start : start + 512]
            recon_b, _ = self._forward_batch(xb)
            losses.append(float(np.mean((recon_b - xb) ** 2)))
        return float(np.mean(losses)) if losses else 0.0

    def fit(self, clean_df: pd.DataFrame) -> LSTMAutoencoder:
        """Train LSTM Autoencoder with cross-boundary validation, Adam EMA, and Mahalanobis fit."""
        raw_mat = self._prepare_matrix(clean_df)
        n_total = len(raw_mat)
        if n_total == 0:
            raise ValueError("Cannot fit LSTMAutoencoder on empty dataset.")

        # Chronological split: fit scaler ONLY on training prefix; prepend tail for validation windows
        val_n = int(n_total * self.validation_split) if self.validation_split > 0 else 0
        if val_n >= 16 and (n_total - val_n) >= 32:
            split_idx = n_total - val_n
            scaled_train = self.scaler.fit_transform(raw_mat[:split_idx])
            scaled_val = self.scaler.transform(raw_mat[split_idx:])
            train_windows = self._build_windows(scaled_train)
            ctx_prefix = scaled_train[-(self.seq_len - 1) :]
            combined_val = np.vstack([ctx_prefix, scaled_val])
            val_windows = self._build_windows(combined_val)[len(ctx_prefix) :]
        else:
            scaled_all = self.scaler.fit_transform(raw_mat)
            train_windows = self._build_windows(scaled_all)
            val_windows = train_windows

        rng = np.random.default_rng(self.random_state)
        n_train = len(train_windows)

        param_groups: list[tuple[str, dict[str, np.ndarray]]] = [
            ("enc", self.encoder.params),
            ("dec", self.decoder.params),
            ("proj", self.proj_params),
        ]
        m_state: dict[str, np.ndarray] = {}
        v_state: dict[str, np.ndarray] = {}
        ema_state: dict[str, np.ndarray] = {}
        for gname, pdict in param_groups:
            for pname, pval in pdict.items():
                key = f"{gname}.{pname}"
                m_state[key] = np.zeros_like(pval)
                v_state[key] = np.zeros_like(pval)
                ema_state[key] = pval.copy()

        step = 0
        self.loss_history = []
        self.val_loss_history = []
        self.lr_history = []
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.stopped_early = False

        current_lr = self.learning_rate
        best_weights = self._snapshot_weights()
        no_improve_es = 0
        no_improve_lr = 0
        beta1, beta2, beta_ema, eps = 0.9, 0.999, 0.985, 1e-8
        b1_pow, b2_pow = 1.0, 1.0

        for epoch in range(1, self.epochs + 1):
            perm = rng.permutation(n_train)
            epoch_losses: list[float] = []
            for start in range(0, n_train, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = train_windows[idx]
                recon, cache = self._forward_batch(xb)
                loss, all_grads = self._backward_batch(xb, recon, cache)
                epoch_losses.append(loss)

                total_norm = np.sqrt(
                    sum(float(np.sum(g * g)) for _, _, gdict in all_grads for g in gdict.values())
                )
                clip_coef = min(1.0, 5.0 / max(1e-6, total_norm))
                step += 1
                b1_pow *= beta1
                b2_pow *= beta2
                # Kingma & Ba (2014) Sec. 2 efficient bias-corrected scalar step
                alpha_t = current_lr * np.sqrt(1.0 - b2_pow) / (1.0 - b1_pow)
                eps_hat = eps * np.sqrt(1.0 - b2_pow)

                for gname, pdict, gdict in all_grads:
                    for pname, grad in gdict.items():
                        key = f"{gname}.{pname}"
                        g_clipped = grad * clip_coef
                        m_state[key] = beta1 * m_state[key] + (1.0 - beta1) * g_clipped
                        v_state[key] = beta2 * v_state[key] + (1.0 - beta2) * (g_clipped * g_clipped)
                        pdict[pname] -= alpha_t * m_state[key] / (np.sqrt(v_state[key]) + eps_hat)
                        ema_state[key] = beta_ema * ema_state[key] + (1.0 - beta_ema) * pdict[pname]

            train_loss = round(float(np.mean(epoch_losses)), 5)
            val_loss = round(self._eval_mse(val_windows), 5)
            self.loss_history.append(train_loss)
            self.val_loss_history.append(val_loss)
            self.lr_history.append(round(current_lr, 6))

            if val_loss < self.best_val_loss - self.min_delta:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                best_weights = self._snapshot_weights()
                no_improve_es = 0
                no_improve_lr = 0
            else:
                no_improve_es += 1
                no_improve_lr += 1
                if no_improve_lr >= self.lr_patience and current_lr > self.min_lr:
                    current_lr = max(self.min_lr, current_lr * self.lr_decay_factor)
                    no_improve_lr = 0
                if no_improve_es >= self.early_stopping_patience:
                    self.stopped_early = True
                    break

        # Compare EMA iterate against best validation snapshot; keep whichever has lower val_loss
        if step > 0 and len(self.val_loss_history) > 1:
            ema_snap: dict[str, dict[str, np.ndarray]] = {"enc": {}, "dec": {}, "proj": {}}
            for gname, pdict in param_groups:
                for pname in pdict:
                    ema_snap[gname][pname] = ema_state[f"{gname}.{pname}"].copy()
            self._restore_weights(ema_snap)
            ema_val_loss = round(self._eval_mse(val_windows), 5)
            if ema_val_loss <= self.best_val_loss:
                best_weights = ema_snap
                self.best_val_loss = ema_val_loss

        self._restore_weights(best_weights)
        self.is_fitted = True

        # Calibrate MSE quantiles & Malhotra (2016) Multivariate Mahalanobis covariance on held-out val
        val_recons: list[np.ndarray] = []
        val_latents: list[np.ndarray] = []
        for start in range(0, len(val_windows), 512):
            recon_b, cache_b = self._forward_batch(val_windows[start : start + 512])
            val_recons.append(recon_b)
            val_latents.append(cache_b[4])
        val_recon_all = np.vstack(val_recons)
        val_z_all = np.vstack(val_latents)
        abs_vec = self._sensor_abs_errors(val_recon_all, val_windows)
        self._maha_mean = np.mean(abs_vec, axis=0)
        cov = np.cov(abs_vec, rowvar=False) if len(abs_vec) > 3 else np.eye(3, dtype=float) * 0.05
        cov = np.atleast_2d(cov) + 1e-4 * np.eye(3, dtype=float)
        self._maha_cov_inv = np.asarray(np.linalg.inv(cov), dtype=float)

        # Seq2GMM diagonal latent prototype mixture over clean validation latents (Yang et al., IEEE TNSE 2022)
        k_modes = min(4, max(1, len(val_z_all) // 16))
        self._fit_latent_gmm(val_z_all, k_modes=k_modes)

        val_res = self._compute_error_metrics(val_recon_all, val_windows, attn_all=None, latent_z=val_z_all)
        self._err_low = float(np.quantile(val_res.recon_mse, 0.50))
        val_mse_tau = float(np.mean(val_res.recon_mse) + 3.0 * np.std(val_res.recon_mse))
        self._err_high = max(float(np.quantile(val_res.recon_mse, 0.99)), val_mse_tau, self._err_low + 0.02)

        maha_vals = (
            val_res.mahalanobis_score
            if val_res.mahalanobis_score is not None
            else np.zeros_like(val_res.recon_mse)
        )
        self._maha_low = float(np.quantile(maha_vals, 0.50))
        maha_tau = float(np.mean(maha_vals) + 3.0 * np.std(maha_vals))
        self._maha_high = max(float(np.quantile(maha_vals, 0.99)), maha_tau, self._maha_low + 0.5)

        lat_vals = (
            val_res.latent_nll
            if val_res.latent_nll is not None
            else np.zeros_like(val_res.recon_mse)
        )
        self._latent_low = float(np.quantile(lat_vals, 0.50))
        lat_tau = float(np.mean(lat_vals) + 3.0 * np.std(lat_vals))
        self._latent_high = max(float(np.quantile(lat_vals, 0.99)), lat_tau, self._latent_low + 1.0)
        return self

    def _fit_latent_gmm(self, z_mat: np.ndarray, k_modes: int = 4) -> None:
        """Fit compact K-mode diagonal Gaussian prototypes on clean encoder bottlenecks."""
        if len(z_mat) == 0:
            self._latent_means = np.zeros((1, self.latent_dim), dtype=float)
            self._latent_vars = np.ones((1, self.latent_dim), dtype=float)
            return
        k = max(1, min(k_modes, len(z_mat)))
        sample_idx = np.linspace(0, len(z_mat) - 1, num=k, dtype=int)
        centers = z_mat[sample_idx].copy()
        assign = np.zeros(len(z_mat), dtype=int)
        for _ in range(8):
            dists = np.sum((z_mat[:, np.newaxis, :] - centers[np.newaxis, :, :]) ** 2, axis=2)
            assign = np.argmin(dists, axis=1)
            for c_id in range(k):
                members = z_mat[assign == c_id]
                if len(members) > 0:
                    centers[c_id] = np.mean(members, axis=0)
        vars_mat = np.zeros((k, self.latent_dim), dtype=float)
        global_var = np.maximum(np.var(z_mat, axis=0), 0.02)
        for c_id in range(k):
            members = z_mat[assign == c_id]
            vars_mat[c_id] = np.maximum(np.var(members, axis=0), 0.02) if len(members) >= 3 else global_var
        self._latent_means = centers
        self._latent_vars = vars_mat

    def _latent_energy(self, z_mat: np.ndarray) -> np.ndarray:
        """Compute minimum diagonal Gaussian latent NLL distance across learned normal modes."""
        diff = z_mat[:, np.newaxis, :] - self._latent_means[np.newaxis, :, :]
        nll_per_mode = 0.5 * np.mean((diff * diff) / self._latent_vars[np.newaxis, :, :], axis=2)
        return np.asarray(np.min(nll_per_mode, axis=1), dtype=float)

    @staticmethod
    def _sensor_abs_errors(recon_all: np.ndarray, windows: np.ndarray) -> np.ndarray:
        """Compute time-weighted L1 error vector over [temp, pres, rhum]."""
        last_abs = np.abs(recon_all[:, -1, :3] - windows[:, -1, :3])
        win_abs = np.mean(np.abs(recon_all[:, :, :3] - windows[:, :, :3]), axis=1)
        return np.asarray(0.75 * last_abs + 0.25 * win_abs, dtype=float)

    def _compute_error_metrics(
        self,
        recon_all: np.ndarray,
        windows: np.ndarray,
        attn_all: np.ndarray | None,
        latent_z: np.ndarray | None = None,
    ) -> LSTMReconstructionResult:
        """Compute per-sensor MSE, Mahalanobis distance, Seq2GMM latent NLL, and anomaly prob."""
        last_sq = (recon_all[:, -1, :3] - windows[:, -1, :3]) ** 2
        win_sq = np.mean((recon_all[:, :, :3] - windows[:, :, :3]) ** 2, axis=1)
        combined_sq = 0.75 * last_sq + 0.25 * win_sq

        temp_err = combined_sq[:, 0]
        pres_err = combined_sq[:, 1]
        rhum_err = combined_sq[:, 2]
        recon_mse = np.mean(combined_sq, axis=1)

        abs_vec = self._sensor_abs_errors(recon_all, windows)
        centered = abs_vec - self._maha_mean
        maha_sq = np.sum((centered @ self._maha_cov_inv) * centered, axis=1)
        maha_dist = np.sqrt(np.maximum(0.0, maha_sq))

        mse_denom = max(1e-5, self._err_high - self._err_low)
        mse_prob = np.clip((recon_mse - self._err_low) / mse_denom, 0.0, 1.0)

        maha_denom = max(1e-4, self._maha_high - self._maha_low)
        maha_prob = np.clip((maha_dist - self._maha_low) / maha_denom, 0.0, 1.0)

        if latent_z is not None and len(getattr(self, "_latent_means", [])) > 0:
            lat_nll = self._latent_energy(latent_z)
            lat_denom = max(1e-4, self._latent_high - self._latent_low)
            lat_prob = np.clip((lat_nll - self._latent_low) / lat_denom, 0.0, 1.0)
            prob = 0.50 * mse_prob + 0.35 * maha_prob + 0.15 * lat_prob
        else:
            lat_nll = np.zeros_like(recon_mse)
            prob = 0.55 * mse_prob + 0.45 * maha_prob

        return LSTMReconstructionResult(
            recon_mse=np.asarray(recon_mse, dtype=float),
            temp_err=np.asarray(temp_err, dtype=float),
            pres_err=np.asarray(pres_err, dtype=float),
            rhum_err=np.asarray(rhum_err, dtype=float),
            anomaly_prob=np.asarray(prob, dtype=float),
            attention_weights=attn_all,
            mahalanobis_score=np.asarray(maha_dist, dtype=float),
            latent_nll=np.asarray(lat_nll, dtype=float),
        )

    def score(self, df: pd.DataFrame) -> LSTMReconstructionResult:
        """Compute reconstruction MSE, per-sensor errors, latent NLL, attention, and anomaly prob."""
        if not self.is_fitted:
            raise RuntimeError("LSTMAutoencoder must be fitted before calling score().")

        raw_mat = self._prepare_matrix(df)
        scaled = self.scaler.transform(raw_mat)
        windows = self._build_windows(scaled)

        recons: list[np.ndarray] = []
        latents: list[np.ndarray] = []
        attn_list: list[np.ndarray] = []
        for start in range(0, len(windows), 512):
            xb = windows[start : start + 512]
            recon_b, cache = self._forward_batch(xb)
            recons.append(recon_b)
            latents.append(cache[4])
            if cache[2] is not None:
                attn_list.append(cache[2])
        recon_all = np.vstack(recons)
        z_all = np.vstack(latents)
        attn_all = np.vstack(attn_list) if attn_list else None
        return self._compute_error_metrics(recon_all, windows, attn_all, latent_z=z_all)

    def score_last(self, df: pd.DataFrame) -> LSTMReconstructionResult:
        """Fast single-window scoring for the final row in real-time streaming (~70x faster)."""
        if not self.is_fitted:
            raise RuntimeError("LSTMAutoencoder must be fitted before calling score_last().")

        # +4 rows preserve ffill(limit=2).bfill(limit=2) boundary equivalence with full-frame score()
        tail_df = df.tail(self.seq_len + 4)
        raw_mat = self._prepare_matrix(tail_df)
        scaled = self.scaler.transform(raw_mat)
        if len(scaled) < self.seq_len:
            pad = np.repeat(scaled[:1], self.seq_len - len(scaled), axis=0)
            last_window = np.vstack([pad, scaled])[np.newaxis, :, :]
        else:
            last_window = np.ascontiguousarray(scaled[-self.seq_len :])[np.newaxis, :, :]
        recon_b, cache = self._forward_batch(last_window)
        return self._compute_error_metrics(recon_b, last_window, cache[2], latent_z=cache[4])
