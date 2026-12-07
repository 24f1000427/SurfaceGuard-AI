param(
    [Parameter(Mandatory = $true)][string]$ProjectId,
    [string]$Region = "asia-south1",
    [string]$ServiceName = "surfaceguard-ai",
    [string]$WandbApiKey = $env:WANDB_API_KEY
)

$ErrorActionPreference = "Stop"

$envVars = "MODEL_NAMES=effnet_b3_unet,WANDB_ENTITY=24f1000427-iit-madras,WANDB_PROJECT=SurfaceGuard AI,AUTO_DOWNLOAD_WANDB=true"
if ($WandbApiKey) {
    $envVars = "$envVars,WANDB_API_KEY=$WandbApiKey"
} else {
    Write-Warning "WANDB_API_KEY is not set. Ensure checkpoints/effnet_b3_unet.pth exists locally before deploying, or pass -WandbApiKey."
}

gcloud run deploy $ServiceName `
    --source . `
    --project $ProjectId `
    --region $Region `
    --platform managed `
    --allow-unauthenticated `
    --memory 2Gi `
    --cpu 2 `
    --port 7860 `
    --set-env-vars $envVars
