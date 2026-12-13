# Offline installation script for proxy/air-gapped Windows environments
python -m pip install --no-index --find-links="$PSScriptRoot\..\wheels" -r "$PSScriptRoot\..\requirements.lock"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Offline wheel install failed."
    exit 1
}
Write-Host "SkyGuard AI dependencies installed offline from wheels/."
