param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonCommand = Get-Command $Python -ErrorAction Stop
$PythonExecutable = if ($PythonCommand.Source) { $PythonCommand.Source } else { $PythonCommand.Name }
$DataRoot = Join-Path $ProjectRoot "data"
$TempConfig = Join-Path ([System.IO.Path]::GetTempPath()) ("heterobudget-baseline-{0}.yaml" -f [guid]::NewGuid())
$Jobs = @(
    @{ Dataset = "Amazon-Ratings"; Model = "weight_tied_resgcn" },
    @{ Dataset = "Amazon-Ratings"; Model = "untied_resgcn" },
    @{ Dataset = "Minesweeper"; Model = "mlp" },
    @{ Dataset = "Minesweeper"; Model = "gcn" },
    @{ Dataset = "Minesweeper"; Model = "weight_tied_resgcn" },
    @{ Dataset = "Minesweeper"; Model = "untied_resgcn" }
)
$Failures = @()
$LocationPushed = $false

try {
    Push-Location $ProjectRoot
    $LocationPushed = $true

    $DeviceCheck = & $PythonExecutable -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"
    if ($LASTEXITCODE -ne 0) {
        throw "Could not determine CUDA availability with '$PythonExecutable'."
    }
    $Device = ($DeviceCheck | Select-Object -Last 1).ToString().Trim()
    if ($Device -notin @("cuda", "cpu")) {
        throw "Unexpected CUDA check output: '$Device'."
    }
    Write-Host "Using device: $Device"
    Write-Host "Results append to results/raw/phase3/runs.jsonl; completed matching successes are skipped."

    for ($Index = 0; $Index -lt $Jobs.Count; $Index++) {
        $Job = $Jobs[$Index]
        $Number = $Index + 1
        Write-Host "[$Number/$($Jobs.Count)] $($Job.Dataset) / $($Job.Model) / split 0 / seed 1"
        Write-Progress -Activity "Baseline split-0 runs" `
            -Status "[$Number/$($Jobs.Count)] $($Job.Dataset) / $($Job.Model)" `
            -PercentComplete (($Number - 1) * 100 / $Jobs.Count)

        $ConfigText = @"
model:
  hidden_channels: 64
  num_layers: 4
experiment:
  kind: baseline
  datasets: [$($Job.Dataset)]
  models: [$($Job.Model)]
  splits: [0]
  seeds: [1]
  depths: [4]
  resume: true
  output_dir: results/raw/phase3
  checkpoint_dir: results/checkpoints/phase3
"@
        Set-Content -LiteralPath $TempConfig -Value $ConfigText -Encoding UTF8

        & $PythonExecutable -m heterobudget.cli experiment `
            --config $TempConfig `
            --root $DataRoot `
            --device $Device
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Run failed for $($Job.Dataset) / $($Job.Model); inspect its JSONL traceback before retrying."
            $Failures += "$($Job.Dataset)/$($Job.Model)"
        }
    }

    Write-Progress -Activity "Baseline split-0 runs" -Completed
    if ($Failures.Count -gt 0) {
        throw "One or more runs failed: $($Failures -join ', '). Failed runs are not skipped on restart."
    }
    Write-Host "All requested missing baseline jobs completed or were skipped as matching successes."
}
finally {
    if ($LocationPushed) {
        Pop-Location
    }
    if (Test-Path -LiteralPath $TempConfig) {
        Remove-Item -LiteralPath $TempConfig
    }
}
