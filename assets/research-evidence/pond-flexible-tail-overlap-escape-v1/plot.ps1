# Draw the measured series directly from the native handback logs.
Add-Type -AssemblyName System.Drawing
$folder=Join-Path $PSScriptRoot 'replay'
$img=[Drawing.Bitmap]::new(1280,820)
$g=[Drawing.Graphics]::FromImage($img)
$g.SmoothingMode='AntiAlias'
$g.TextRenderingHint='AntiAliasGridFit'
$g.Clear([Drawing.ColorTranslator]::FromHtml('#F7FAF9'))
function Ink([string]$hex){return [Drawing.ColorTranslator]::FromHtml($hex)}
function Caption([string]$s,$x,$y,$size,$color='#183B39',$style='Regular'){
    $f=[Drawing.Font]::new('Segoe UI',[float]$size,[Drawing.FontStyle]$style,[Drawing.GraphicsUnit]::Pixel)
    $b=[Drawing.SolidBrush]::new((Ink $color))
    $g.DrawString($s,$f,$b,[float]$x,[float]$y)
    $f.Dispose()
    $b.Dispose()
}
function Rule($x1,$y1,$x2,$y2,$col,$w=1,$dash=$false){
    $p=[Drawing.Pen]::new((Ink $col),[float]$w)
    if($dash){$p.DashStyle='Dash'}
    $g.DrawLine($p,[float]$x1,[float]$y1,[float]$x2,[float]$y2)
    $p.Dispose()
}
$colors=@('#bb3b31','#6D52A7','#00766F')
$logs=@{}
foreach($id in @(10,12,14)){$logs[$id]=Import-Csv (Join-Path $folder "paths/74240-$id.csv")}
Caption 'One left request changed the approach' 50 20 35 '#183B39' Bold
Caption 'At 24:44.8, each branch requested 12 mm/s for 0.8 s. The same frozen chooser then took over.' 52 72 21
$labels=@('Continue right, 8°/s','Straighten, 0°/s','Reverse left, 8°/s')
for($i=0;$i -lt 3;$i++){
    $x=58+385*$i
    Rule $x 139 ($x+53) 139 $colors[$i] 4 ($i -eq 1)
    Caption $labels[$i] ($x+64) 122 21 $colors[$i] Bold
}
foreach($chart in @(0,1)){
    $top=224+275*$chart
    $height=186
    if($chart -eq 0){$max=25;$key='com_speed_mm_s';$ticks=5;Caption 'Whole-body speed (mm/s)' 50 ($top-48) 22 '#183B39' Bold}
    else{$max=60;$key='clearance_mm';$ticks=4;Caption 'Whole-body clearance bound (mm)' 50 ($top-48) 22 '#183B39' Bold}
    for($i=0;$i -le $ticks;$i++){
        $y=$top+$height*$i/$ticks
        Rule 103 $y 1191 $y '#CCDAD8'
        Caption ([string]($max-$max*$i/$ticks)) 57 ($y-13) 18 '#43615F'
    }
    for($i=0;$i -le 32;$i+=4){
        $x=103+34*$i
        Rule $x $top $x ($top+$height) '#DCE7E5'
        if($chart -eq 1){Caption ([string]$i) ($x-9) ($top+$height+8) 18 '#43615F'}
    }
    foreach($id in @(10,12,14)){
        $i=@(10,12,14).IndexOf($id)
        $before=$null
        foreach($r in $logs[$id]){
            if([double]$r.time_s -gt 1516.8001 -or $r.fault -ne '0'){break}
            $x=103+34*([double]$r.time_s-1484.8)
            $y=$top+$height*(1-[double]$r.$key/$max)
            if($null -ne $before){Rule $before[0] $before[1] $x $y $colors[$i] 4 ($i -eq 1)}
            $before=@($x,$y)
        }
        $b=[Drawing.SolidBrush]::new((Ink $colors[$i]))
        $g.FillEllipse($b,[float]($x-5),[float]($y-5),10,10)
        $b.Dispose()
        if($chart -eq 0 -and $id -ne 14){Caption 'Stop' ($x-23) ($y-37) 17 $colors[$i] Bold}
    }
}
Caption 'Seconds after the request' 508 724 20 '#183B39' Bold
Caption 'Points are 0.8 s apart. Lines end at the last decision before a stop or at 32 s. Only the left turn finished this comparison.' 50 776 18 '#43615F'
$img.Save((Join-Path $PSScriptRoot 'approach.png'),[Drawing.Imaging.ImageFormat]::Png)
$g.Dispose()
$img.Dispose()
