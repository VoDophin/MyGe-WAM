# One-click Git initialization & sync script for MyGe-WAM (Windows PowerShell)
# Usage (after ensuring `git` is installed & in PATH):
#   powershell -ExecutionPolicy Bypass -File scripts\init_myge_wam_git.ps1
#
# What it does safely:
# 1. Initializes git repo on `agent/autonomous` (keeping unrelated personal note `结论.md` excluded locally)
# 2. Configures remote `origin` -> https://github.com/VoDophin/MyGe-WAM.git
# 3. Configures read-only reference remote `upstream` -> https://github.com/KarasuAk1/vla-repr.git
# 4. Commits Wave 0 autonomous research OS + P0 fixes + tools + tests
# 5. Pushes `agent/autonomous` to `origin`

$ErrorActionPreference = "Stop"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Error "git.exe not found in PATH. Install Git first (e.g. 'winget install --id Git.Git -e') and re-run."
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not (Test-Path ".git")) {
    git init -b main
}

# Keep personal note `结论.md` locally excluded (never deleted, never committed)
$ExcludeFile = ".git\info\exclude"
if (-not (Select-String -Path $ExcludeFile -Pattern "结论.md" -Quiet -ErrorAction SilentlyContinue)) {
    Add-Content -Path $ExcludeFile -Value "`n# Local personal note (excluded from commits)`n结论.md"
}

# Wire remotes
$Remotes = git remote
if ($Remotes -notcontains "origin") {
    git remote add origin https://github.com/VoDophin/MyGe-WAM.git
} else {
    git remote set-url origin https://github.com/VoDophin/MyGe-WAM.git
}
if ($Remotes -notcontains "upstream") {
    git remote add upstream https://github.com/KarasuAk1/vla-repr.git
}

# Switch to agent/autonomous working branch
git checkout -B agent/autonomous

git add -A
git status --short

git commit -m "chore(myge-wam): bootstrap autonomous research OS, P0 aux-stream fixes, analysis & calibration tools"
Write-Host "Committed locally on branch 'agent/autonomous'. Pushing to origin..."
git push -u origin agent/autonomous
Write-Host "Done! View repo at https://github.com/VoDophin/MyGe-WAM"
