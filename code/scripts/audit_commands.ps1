$ErrorActionPreference = "Continue"

$projectRoot = "D:\brain_tumor_project"
$dataRoot = Join-Path $projectRoot "predict_gbm"
$csvPath = Join-Path $projectRoot "results\coverage_v2.csv"
$logDir = Join-Path $projectRoot "logs"

New-Item -ItemType Directory -Path $logDir -Force | Out-Null

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$report = Join-Path $logDir "plan_audit_$stamp.txt"

Start-Transcript -Path $report -Force | Out-Null

try {
    Write-Host "=== PLAN FILE AUDIT ==="
    Write-Host "Data root: $dataRoot"
    Write-Host "Coverage CSV: $csvPath"

    if (Test-Path -LiteralPath $dataRoot) {
        $dirs = @(Get-ChildItem -LiteralPath $dataRoot `
            -Directory -Recurse -ErrorAction SilentlyContinue |
            Where-Object {
                $_.Name -match '^(tum_gbm_|Patient-|RHUH-)'
            })

        Write-Host "`nSubject folders found: $($dirs.Count)"

        foreach ($plan in @(
            "lmi_plan.nii.gz",
            "gliomap_plan.nii.gz"
        )) {
            $present = @($dirs | Where-Object {
                Test-Path -LiteralPath (
                    Join-Path $_.FullName $plan
                )
            })

            $missing = @($dirs | Where-Object {
                -not (Test-Path -LiteralPath (
                    Join-Path $_.FullName $plan
                ))
            })

            Write-Host "`n=== $plan ==="
            Write-Host "Present: $($present.Count)"
            Write-Host "Missing: $($missing.Count)"

            foreach ($d in $missing) {
                Write-Host "MISSING FILE: $($d.Name)"
            }
        }
    }
    else {
        Write-Host "ERROR: Dataset folder not found."
    }

    if (Test-Path -LiteralPath $csvPath) {
        $rows = @(Import-Csv -LiteralPath $csvPath |
            Where-Object { $_.plan -ieq "gliomap_plan" })

        $covered = @{}
        foreach ($row in $rows) {
            $key = $row.subject.Trim().ToLowerInvariant()
            $covered[$key] = $true
        }

        Write-Host "`n=== GLIOMAP CSV CROSS-CHECK ==="
        Write-Host "Coverage rows: $($rows.Count)"

        if ($dirs) {
            foreach ($d in $dirs) {
                $key = $d.Name.Trim().ToLowerInvariant()
                $file = Join-Path $d.FullName "gliomap_plan.nii.gz"
                $hasFile = Test-Path -LiteralPath $file
                $hasRow = $covered.ContainsKey($key)

                if ($hasFile -and -not $hasRow) {
                    Write-Host "FILE EXISTS, CSV ROW MISSING: $($d.Name)"
                }
                elseif (-not $hasFile -and $hasRow) {
                    Write-Host "CSV ROW EXISTS, FILE MISSING: $($d.Name)"
                }
            }
        }
    }
    else {
        Write-Host "`nWARNING: Coverage CSV not found."
    }
}
finally {
    Stop-Transcript | Out-Null
}

Write-Host "`nAudit report: $report"