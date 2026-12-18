#!/usr/bin/env bash
# Provision Blob + Cosmos DB + Redis and deploy the API to Azure Container Apps with autoscaling.
# Requires: az CLI logged in (`az login`) with a subscription that can create these resources.
#
#   RG=hgr-rg LOCATION=eastus ./infra/deploy_azure.sh
#
# Secrets (Azure OpenAI key) are passed via env, never committed:  AOAI_ENDPOINT, AOAI_KEY, AOAI_DEPLOYMENT
set -euo pipefail

RG=${RG:-hgr-rg}; LOCATION=${LOCATION:-eastus}; SUFFIX=${SUFFIX:-$RANDOM}
ACR=${ACR:-hgracr$SUFFIX}; COSMOS=${COSMOS:-hgr-cosmos-$SUFFIX}; STORAGE=${STORAGE:-hgrblob$SUFFIX}
REDIS=${REDIS:-hgr-redis-$SUFFIX}; ENV_NAME=${ENV_NAME:-hgr-env}; APP=${APP:-hgr-api}
: "${AOAI_ENDPOINT:?set AOAI_ENDPOINT}"; : "${AOAI_KEY:?set AOAI_KEY}"

az group create -n "$RG" -l "$LOCATION" -o none
az acr create -g "$RG" -n "$ACR" --sku Basic --admin-enabled true -o none
az cosmosdb create -g "$RG" -n "$COSMOS" --kind GlobalDocumentDB --default-consistency-level Session -o none
az storage account create -g "$RG" -n "$STORAGE" --sku Standard_LRS -o none
az redis create -g "$RG" -n "$REDIS" -l "$LOCATION" --sku Basic --vm-size c1 -o none   # ~15 min to provision

COSMOS_ENDPOINT=$(az cosmosdb show -g "$RG" -n "$COSMOS" --query documentEndpoint -o tsv)
COSMOS_KEY=$(az cosmosdb keys list -g "$RG" -n "$COSMOS" --query primaryMasterKey -o tsv)
BLOB_CS=$(az storage account show-connection-string -g "$RG" -n "$STORAGE" -o tsv)
REDIS_HOST=$(az redis show -g "$RG" -n "$REDIS" --query hostName -o tsv)
REDIS_KEY=$(az redis list-keys -g "$RG" -n "$REDIS" --query primaryKey -o tsv)

az acr build -g "$RG" -r "$ACR" -t hgr-api:latest .
az containerapp env create -g "$RG" -n "$ENV_NAME" -l "$LOCATION" -o none

az containerapp create -g "$RG" -n "$APP" --environment "$ENV_NAME" \
  --image "$ACR.azurecr.io/hgr-api:latest" --registry-server "$ACR.azurecr.io" \
  --registry-username "$ACR" --registry-password "$(az acr credential show -n "$ACR" --query 'passwords[0].value' -o tsv)" \
  --target-port 8000 --ingress external --cpu 2 --memory 4Gi \
  --min-replicas 2 --max-replicas 20 \
  --scale-rule-name http-concurrency --scale-rule-type http --scale-rule-http-concurrency 30 \
  --secrets cosmos-key="$COSMOS_KEY" blob-cs="$BLOB_CS" redis-key="$REDIS_KEY" aoai-key="$AOAI_KEY" \
  --env-vars HGR_STORE_BACKEND=azure HGR_LLM_PROVIDER=azure_openai \
     HGR_COSMOS_ENDPOINT="$COSMOS_ENDPOINT" HGR_COSMOS_KEY=secretref:cosmos-key \
     HGR_BLOB_CONNECTION_STRING=secretref:blob-cs \
     HGR_REDIS_URL="rediss://:$REDIS_KEY@$REDIS_HOST:6380/0" \
     AZURE_OPENAI_ENDPOINT="$AOAI_ENDPOINT" AZURE_OPENAI_API_KEY=secretref:aoai-key OPENAI_API_VERSION="${OPENAI_API_VERSION:-2024-10-21}" \
  -o none

FQDN=$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)
echo "Deployed: https://$FQDN   (health: https://$FQDN/health)"
echo "Load test: BASE_URL=https://$FQDN k6 run tests/load/k6_stress_test.js"
