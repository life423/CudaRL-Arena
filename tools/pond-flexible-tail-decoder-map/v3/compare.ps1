#requires -Version 7.0
param(
    [Parameter(Mandatory)][string]$Evidence,
    [Parameter(Mandatory)][string]$Baseline
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Score the archived CSV values as written, without rounding or a comparison epsilon.
function Read-DecimalField($row, $key) {
    [decimal]::Parse($row.$key, [Globalization.NumberStyles]::Float, [cultureinfo]::InvariantCulture)
}
function Test-CompletedTrial($row) {
    $row.fault -ceq '0' -and $row.class -cin 'full','biased','collapsed' -and
        $row.accepted -ceq '4800' -and $row.attempted -ceq '4800'
}
function Read-Trials($folder) {
    $index = @{}
    foreach ($row in (Import-Csv -LiteralPath (Join-Path $folder 'cases.csv'))) {
        $id = [int]::Parse($row.id)
        if ($id -lt 0 -or $id -ge 1056 -or $index.ContainsKey($id)) { throw "Invalid or duplicate trial $id in $folder" }
        $index[$id] = $row
    }
    if (!$index.Count) { throw "Empty cases.csv in $folder" }
    $index
}

$pairsFile = Join-Path $Evidence 'pairs.csv'
$levelsFile = Join-Path $Evidence 'levels.csv'
$verdictFile = Join-Path $Evidence 'verdict.json'
foreach ($path in $pairsFile,$levelsFile,$verdictFile) {
    if (Test-Path -LiteralPath $path) { throw "Refusing to overwrite $path" }
}
$v1 = Read-Trials $Baseline
$trials = Read-Trials $Evidence
$pairs = @(foreach ($id in ($trials.Keys | Sort-Object)) {
    $r = $trials[$id]
    $b = $v1[$id]
    if (!$b -or !(Test-CompletedTrial $b)) { throw "Missing or incomplete reference $id" }
    foreach ($key in 'motor','mode','phase','reflected','side','trim_step','trim') {
        if ($r.$key -cne $b.$key) { throw "Mismatched $key for trial $id" }
    }
    # Side is the requested course. Negative held trim aligns with left, positive with right.
    $direction = if ($r.side -ceq 'left') { 1 } else { -1 }
    $dose = [int]$r.trim_step
    $arm = if (!$dose) { 'zero' } elseif ($dose*$direction -lt 0) { 'aligned' } else { 'opposed' }
    $done = Test-CompletedTrial $r
    $p = [ordered]@{
        id=$id; motor=$r.motor; mode=$r.mode; phase=$r.phase; reflected=$r.reflected
        side=$r.side; trim_step=$dose; trim=$r.trim; arm=$arm; completed=$done; fault=$r.fault
        baseline_class=$b.class; class=$r.class; collapsed=($done -and $r.class -ceq 'collapsed')
        course_loss=$false; zero_speed_violation=$false
    }
    foreach ($window in 'late','all') {
        $course = "${window}_course_change_deg"
        $speed = "${window}_speed_mm_s"
        $refAngle = (Read-DecimalField $b $course)*$direction
        $refSpeed = Read-DecimalField $b $speed
        $p["${window}_v1_directed_deg"] = $refAngle
        $p["${window}_v1_speed_mm_s"] = $refSpeed
        foreach ($field in 'directed_deg','delta_deg','reversal','wrong_way','overshoot','speed_mm_s','delta_mm_s','zero_error_pct') {
            $p["${window}_$field"] = $null
        }
        if (!$done) { continue }
        if ([string]::IsNullOrWhiteSpace($r.$course)) {
            $p.course_loss = $true
        } else {
            $angle = (Read-DecimalField $r $course)*$direction
            $p["${window}_directed_deg"] = $angle
            $p["${window}_delta_deg"] = $angle - $refAngle
            $p["${window}_reversal"] = ($angle*$refAngle -lt 0)
            $p["${window}_wrong_way"] = ($angle -lt 0)
            $p["${window}_overshoot"] = ($angle -gt 30)
            if ($angle -lt $refAngle -or $angle -le 0) { $p.course_loss = $true }
        }
        $v = Read-DecimalField $r $speed
        $p["${window}_speed_mm_s"] = $v
        $p["${window}_delta_mm_s"] = $v - $refSpeed
        if ($arm -eq 'zero') {
            if ($refSpeed -le 0) { throw "Nonpositive zero-trim reference speed in $id" }
            $errorAbs = [math]::Abs($v - $refSpeed)
            $p["${window}_zero_error_pct"] = 100*$errorAbs/$refSpeed
            if (10*$errorAbs -gt $refSpeed) { $p.zero_speed_violation = $true }
        }
    }
    [pscustomobject]$p
})

# Means use matched completions only. Keep stopped trials visible in the counts.
$levels = foreach ($g in ($pairs | Group-Object motor,mode,side,trim_step)) {
    $first = $g.Group[0]
    $finished = @($g.Group.Where({ $_.completed }))
    $level = [ordered]@{
        motor=$first.motor; mode=$first.mode; side=$first.side; trim_step=$first.trim_step
        trim=$first.trim; arm=$first.arm; trials=$g.Count; completed=$finished.Count
        stopped=($g.Count-$finished.Count); collapses=$finished.Where({ $_.collapsed }).Count
        course_losses=$finished.Where({ $_.course_loss }).Count
        zero_speed_violations=$finished.Where({ $_.zero_speed_violation }).Count
    }
    foreach ($window in 'late','all') {
        foreach ($field in 'v1_directed_deg','directed_deg','delta_deg','v1_speed_mm_s','speed_mm_s','delta_mm_s') {
            $key = "${window}_$field"
            $values = @($finished.Where({ $null -ne $_.$key }))
            $level["mean_$key"] = if ($values.Count) { ($values | Measure-Object $key -Average).Average }
        }
    }
    [pscustomobject]$level
}

# Opposed trims and even projection are descriptive. A partial sweep cannot qualify.
$aligned = @($pairs.Where({ $_.mode -eq 'native' -and $_.arm -eq 'aligned' -and $_.completed }))
$zero = @($pairs.Where({ $_.mode -eq 'native' -and $_.arm -eq 'zero' -and $_.completed }))
$verdict = [ordered]@{
    trials=$pairs.Count; aligned_completed=$aligned.Count; aligned_collapses=$aligned.Where({ $_.collapsed }).Count
    course_losses=$aligned.Where({ $_.course_loss }).Count
    zero_completed=$zero.Count; zero_collapses=$zero.Where({ $_.collapsed }).Count
    zero_speed_violations=$zero.Where({ $_.zero_speed_violation }).Count
    max_zero_speed_error_pct=if ($zero.Count) {
        (@($zero.late_zero_error_pct; $zero.all_zero_error_pct) | Measure-Object -Maximum).Maximum
    }
}
$verdict.native_pass = ($aligned.Count -eq 240 -and $zero.Count -eq 48 -and
    !$verdict.aligned_collapses -and !$verdict.course_losses -and
    !$verdict.zero_collapses -and !$verdict.zero_speed_violations)
$pairs | Export-Csv -LiteralPath $pairsFile -NoTypeInformation -NoClobber
$levels | Export-Csv -LiteralPath $levelsFile -NoTypeInformation -NoClobber
$verdict | ConvertTo-Json | Out-File -LiteralPath $verdictFile -Encoding utf8 -NoClobber
