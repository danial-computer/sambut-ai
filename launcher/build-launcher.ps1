param([string]$Output = "$env:USERPROFILE\Desktop\SAMBUT Demo.exe")
$ErrorActionPreference = "Stop"
$compiler = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path $compiler)) { throw "C# compiler not found" }
& $compiler /nologo /target:winexe /optimize+ "/out:$Output" /reference:System.Windows.Forms.dll /reference:System.Drawing.dll /reference:System.Web.Extensions.dll "$PSScriptRoot\SambutDemo.cs"
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Output)) { throw "Launcher build failed" }
Get-Item $Output | Select-Object FullName,Length,LastWriteTime
