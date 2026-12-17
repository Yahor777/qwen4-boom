$ErrorActionPreference='SilentlyContinue'
$cats=[System.Diagnostics.PerformanceCounterCategory]::GetCategories()
foreach($c in $cats){
  if($c.CategoryName -match 'disk|диск|physical|физ'){
    Write-Output "CATEGORY $($c.CategoryName)"
    try { $c.GetCounters() | Select-Object -First 8 | ForEach-Object { Write-Output "  COUNTER $($_.CounterName)" } } catch {}
  }
}
