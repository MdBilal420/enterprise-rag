#!/usr/bin/env bash
# Start the hobby demo stack: NAT + ALB + 1 API task + 1 UI task.
set -euo pipefail

export AWS_REGION="${AWS_REGION:-ap-southeast-2}"
export AWS_DEFAULT_REGION="$AWS_REGION"

CLUSTER="enterprise-rag"
API_SERVICE="rag-api"
UI_SERVICE="rag-ui"
ALB_NAME="rag-alb"
PRIVATE_RT_NAME="rag-private-rt"

need() {
  command -v "$1" >/dev/null 2>&1 || { echo "Missing required command: $1" >&2; exit 1; }
}

need aws
need python3
need curl

if ! aws sts get-caller-identity >/dev/null 2>&1; then
  echo "AWS session expired. Run: aws login" >&2
  exit 1
fi

vpc_id() {
  aws ec2 describe-vpcs --filters Name=tag:Name,Values=rag-vpc --query 'Vpcs[0].VpcId' --output text
}

subnet_id() {
  aws ec2 describe-subnets --filters Name=tag:Name,Values="$1" --query 'Subnets[0].SubnetId' --output text
}

sg_id() {
  aws ec2 describe-security-groups --filters Name=group-name,Values="$1" Name=vpc-id,Values="$VPC_ID" --query 'SecurityGroups[0].GroupId' --output text
}

VPC_ID=$(vpc_id)
PUBLIC_SUBNET_1=$(subnet_id "rag-public-ap-southeast-2a")
PUBLIC_SUBNET_2=$(subnet_id "rag-public-ap-southeast-2b")
ALB_SG=$(sg_id "rag-alb-sg")
PRIVATE_RT=$(aws ec2 describe-route-tables --filters Name=tag:Name,Values="$PRIVATE_RT_NAME" Name=vpc-id,Values="$VPC_ID" --query 'RouteTables[0].RouteTableId' --output text)
API_TG_ARN=$(aws elbv2 describe-target-groups --names rag-api-tg --query 'TargetGroups[0].TargetGroupArn' --output text)
UI_TG_ARN=$(aws elbv2 describe-target-groups --names rag-ui-tg --query 'TargetGroups[0].TargetGroupArn' --output text)

echo "Using VPC $VPC_ID"

# --- NAT Gateway ---
NAT_GW_ID=$(aws ec2 describe-nat-gateways \
  --filter Name=vpc-id,Values="$VPC_ID" Name=state,Values=available,pending \
  --query 'NatGateways[0].NatGatewayId' --output text)

if [[ "$NAT_GW_ID" == "None" || -z "$NAT_GW_ID" ]]; then
  echo "Creating NAT Gateway..."
  EIP_ALLOC=$(aws ec2 allocate-address --domain vpc --query AllocationId --output text)
  aws ec2 create-tags --resources "$EIP_ALLOC" --tags Key=Name,Value=rag-nat-eip
  NAT_GW_ID=$(aws ec2 create-nat-gateway \
    --subnet-id "$PUBLIC_SUBNET_1" \
    --allocation-id "$EIP_ALLOC" \
    --tag-specifications "ResourceType=natgateway,Tags=[{Key=Name,Value=rag-nat}]" \
    --query 'NatGateway.NatGatewayId' --output text)
else
  echo "NAT Gateway already present: $NAT_GW_ID"
fi

echo "Waiting for NAT Gateway $NAT_GW_ID..."
aws ec2 wait nat-gateway-available --nat-gateway-ids "$NAT_GW_ID"

aws ec2 delete-route --route-table-id "$PRIVATE_RT" --destination-cidr-block 0.0.0.0/0 >/dev/null 2>&1 || true
aws ec2 create-route \
  --route-table-id "$PRIVATE_RT" \
  --destination-cidr-block 0.0.0.0/0 \
  --nat-gateway-id "$NAT_GW_ID" >/dev/null
echo "Private route now uses $NAT_GW_ID"

# --- Load balancer ---
ALB_ARN=$(aws elbv2 describe-load-balancers --names "$ALB_NAME" --query 'LoadBalancers[0].LoadBalancerArn' --output text 2>/dev/null || true)
if [[ -z "${ALB_ARN}" || "$ALB_ARN" == "None" ]]; then
  echo "Creating Application Load Balancer..."
  ALB_ARN=$(aws elbv2 create-load-balancer \
    --name "$ALB_NAME" \
    --type application \
    --scheme internet-facing \
    --security-groups "$ALB_SG" \
    --subnets "$PUBLIC_SUBNET_1" "$PUBLIC_SUBNET_2" \
    --query 'LoadBalancers[0].LoadBalancerArn' --output text)
else
  echo "Load balancer already present"
fi

ALB_DNS=$(aws elbv2 describe-load-balancers --load-balancer-arns "$ALB_ARN" --query 'LoadBalancers[0].DNSName' --output text)

LISTENER_ARN=$(aws elbv2 describe-listeners --load-balancer-arn "$ALB_ARN" --query 'Listeners[0].ListenerArn' --output text 2>/dev/null || true)
if [[ -z "${LISTENER_ARN}" || "$LISTENER_ARN" == "None" ]]; then
  LISTENER_ARN=$(aws elbv2 create-listener \
    --load-balancer-arn "$ALB_ARN" \
    --protocol HTTP --port 80 \
    --default-actions Type=forward,TargetGroupArn="$API_TG_ARN" \
    --query 'Listeners[0].ListenerArn' --output text)
  aws elbv2 create-rule \
    --listener-arn "$LISTENER_ARN" \
    --priority 10 \
    --conditions Field=path-pattern,Values='/ui*' \
    --actions Type=forward,TargetGroupArn="$UI_TG_ARN" >/dev/null
fi

echo "ALB DNS: $ALB_DNS"

# --- Point UI at the current ALB ---
aws ecs describe-task-definition --task-definition "$UI_SERVICE" --query taskDefinition > /tmp/rag-ui-live.json
python3 - "$ALB_DNS" <<'PY'
import json, sys
alb = sys.argv[1]
td = json.load(open("/tmp/rag-ui-live.json"))
for key in [
    "taskDefinitionArn", "revision", "status", "requiresAttributes",
    "compatibilities", "registeredAt", "registeredBy",
]:
    td.pop(key, None)
for env in td["containerDefinitions"][0].setdefault("environment", []):
    if env["name"] == "BACKEND_URL":
        env["value"] = f"http://{alb}"
        break
else:
    td["containerDefinitions"][0]["environment"].append(
        {"name": "BACKEND_URL", "value": f"http://{alb}"}
    )
json.dump(td, open("/tmp/rag-ui-live.json", "w"))
PY
UI_TD=$(aws ecs register-task-definition --cli-input-json file:///tmp/rag-ui-live.json --query 'taskDefinition.taskDefinitionArn' --output text)

echo "Starting 1 API task and 1 UI task..."
aws ecs update-service --cluster "$CLUSTER" --service "$API_SERVICE" --desired-count 1 >/dev/null
aws ecs update-service --cluster "$CLUSTER" --service "$UI_SERVICE" --desired-count 1 --task-definition "$UI_TD" >/dev/null

echo "Waiting for services to become stable..."
aws ecs wait services-stable --cluster "$CLUSTER" --services "$API_SERVICE" "$UI_SERVICE"

echo "Checking health..."
for i in $(seq 1 30); do
  if curl -fsS -m 10 "http://${ALB_DNS}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 5
done

echo
echo "Demo is starting. It can take a few more minutes for /ready and the UI."
echo "API:  http://${ALB_DNS}"
echo "UI:   http://${ALB_DNS}/ui/"
echo "Health:"
curl -sS -m 15 "http://${ALB_DNS}/health" || true
echo
echo "When finished, stop billing with: ./scripts/demo-stop.sh"
