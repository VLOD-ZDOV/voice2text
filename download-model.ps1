<#
.SYNOPSIS
    Скачивает GGML-модель Whisper для whisper.cpp в .\models

.DESCRIPTION
    Windows-версия download-model.sh.

    Модели:
      базовые:      tiny | base | small | medium | large-v3
      быстрая:      large-v3-turbo
      квантованные: small-q8_0 | medium-q5_0 | large-v3-turbo-q8_0 | ...

    Полный список файлов: https://huggingface.co/ggerganov/whisper.cpp/tree/main

.EXAMPLE
    .\download-model.ps1
    .\download-model.ps1 large-v3-turbo-q8_0
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Model = 'small'
)

$ErrorActionPreference = 'Stop'

# Скрипт кладёт модель рядом с собой, а не в текущую папку консоли.
$destDir = Join-Path $PSScriptRoot 'models'
$out = Join-Path $destDir "ggml-$Model.bin"
$tmp = "$out.part"
$url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-$Model.bin"

if (Test-Path -LiteralPath $out) {
    Write-Host "Модель уже есть: $out"
    exit 0
}

New-Item -ItemType Directory -Force -Path $destDir | Out-Null

Write-Host "Скачиваю ggml-$Model.bin..."
# Прогресс-бар Invoke-WebRequest на файлах в сотни МБ замедляет загрузку в разы.
$prevProgress = $ProgressPreference
$ProgressPreference = 'SilentlyContinue'
try {
    # Качаем во временный файл: прерванная загрузка не оставит битую «готовую» модель.
    Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing
    Move-Item -LiteralPath $tmp -Destination $out -Force
}
catch {
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force }
    throw
}
finally {
    $ProgressPreference = $prevProgress
}

Write-Host "Готово: $out"
