$env:GRADIO_TEMP_DIR = Join-Path $PSScriptRoot ".gradio-cache"
$env:PYTHONPATH=(Resolve-Path "$PSScriptRoot/../AI/.venv-khr3/Lib/site-packages").Path
$env:GRADIO_ANALYTICS_ENABLED='False'
python "$PSScriptRoot/jamit_gradio.py"
