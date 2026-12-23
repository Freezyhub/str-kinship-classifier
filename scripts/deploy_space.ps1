<#
.SYNOPSIS
    Publish this app to a Hugging Face Space.

.DESCRIPTION
    Clones the Space repository into a temporary folder, copies in only the
    files the app needs, uses huggingface/README.md as the Space card, then
    commits and pushes. Nothing in this repository is modified.

    Create the Space first at https://huggingface.co/new-space
      SDK: Streamlit    Hardware: CPU basic (free)

    Authentication: when git asks, the username is your Hugging Face username
    and the password is an access token with WRITE scope, from
    https://huggingface.co/settings/tokens

.PARAMETER Space
    The Space id, as "<username>/<space-name>".

.PARAMETER WorkDir
    Where to clone. Defaults to a new folder under $env:TEMP.

.EXAMPLE
    .\scripts\deploy_space.ps1 -Space Freezyhub/str-kinship-classifier
#>
param(
    [Parameter(Mandatory = $true)][string]$Space,
    [string]$WorkDir = (Join-Path $env:TEMP ("hf-space-" + [guid]::NewGuid().ToString("N").Substring(0, 8)))
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot

# Files the Space needs. Everything else - notebooks, tests, docs - stays out,
# so the Space stays small and builds quickly.
# docs/ carries the paper's figures and notebooks/ the provenance record;
# both are read by pages, so a Space without them shows errors.
$items = @("app.py", "home.py", "requirements.txt", "views", "kinship", "artifacts", "data", "docs", "notebooks", ".streamlit")

foreach ($item in $items) {
    if (-not (Test-Path (Join-Path $repo $item))) {
        throw "Missing from the repository: $item"
    }
}
$card = Join-Path $repo "huggingface\README.md"
if (-not (Test-Path $card)) { throw "Missing the Space card: huggingface\README.md" }

Write-Host "Cloning https://huggingface.co/spaces/$Space"
git clone "https://huggingface.co/spaces/$Space" $WorkDir
if ($LASTEXITCODE -ne 0) { throw "Clone failed. Create the Space first, and check the id." }

# Clear the Space's previous contents, keeping its git history.
Get-ChildItem -Path $WorkDir -Force |
    Where-Object { $_.Name -ne ".git" } |
    Remove-Item -Recurse -Force

foreach ($item in $items) {
    Copy-Item -Path (Join-Path $repo $item) -Destination $WorkDir -Recurse -Force
    Write-Host "  + $item"
}
Copy-Item -Path $card -Destination (Join-Path $WorkDir "README.md") -Force
Write-Host "  + README.md (Space card)"

# Python caches must not travel.
Get-ChildItem -Path $WorkDir -Include "__pycache__" -Recurse -Directory -Force |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Push-Location $WorkDir
try {
    git add -A
    $pending = git status --porcelain
    if (-not $pending) {
        Write-Host "The Space already matches this repository. Nothing to push."
        return
    }

    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm"
    git commit -m "Deploy from str-kinship-classifier ($stamp)"
    git push
    if ($LASTEXITCODE -ne 0) { throw "Push failed. Check that your token has WRITE scope." }

    Write-Host ""
    Write-Host "Deployed. The Space builds in a few minutes:"
    Write-Host "  https://huggingface.co/spaces/$Space"
}
finally {
    Pop-Location
}
