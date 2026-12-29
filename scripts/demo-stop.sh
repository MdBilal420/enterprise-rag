#!/usr/bin/env bash
# Stop the hobby demo stack and remove hourly NAT/ALB/public-IP charges.
set -euo pipefail

export AWS_REGION="${AWS_REGION:-ap-southeast-2}"
export AWS_DEFAULT_REGION="$AWS_REGION"

CLUSTER="enterprise-rag"
ALB_NAME="rag-alb"

need() {
  command -v "$1" >/dev/null 2>&1 || { echo "Missing required command: $1" >&2; exit 1; }
}

need aws

if ! aws sts get-caller-identity >/dev/null 2>&1; then
  echo "AWS session expired. Run: aws login" >&2
  exit 1
fi

echo "Stopping API and UI tasks..."
aws ecs update-service --cluster "$CLUSTER" --service rag-api --desired-count 0 >/dev/null
aws ecs update-service --cluster "$CLUSTER" --service rag-ui --desired-count 0 >/dev/null
aws ecs wait services-stable --cluster "$CLUSTER" --services rag-api rag-ui
echo "Tasks stopped"

ALB_ARN=$(aws elbv2 describe-load-balancers --names "$ALB_NAME" --query 'LoadBalancers[0].LoadBalancerArn' --output text 2>/dev/null || true)
if [[ -n "${ALB_ARN}" && "$ALB_ARN" != "None" ]]; then
  echo "Deleting load balancer..."
  aws elbv2 delete-load-balancer --load-balancer-arn "$ALB_ARN"
  for i in $(seq 1 36); do
    if ! aws elbv2 describe-load-balancers --names "$ALB_NAME" >/dev/null 2>&1; then
      echo "Load balancer deleted"
      break
    fi
    sleep 5
  done
else
  echo "No load balancer to delete"
fi

NAT_IDS=$(aws ec2 describe-nat-gateways \
  --filter Name=tag:Name,Values=rag-nat Name=state,Values=available,pending \
  --query 'NatGateways[].NatGatewayId' --output text)

if [[ -z "${NAT_IDS}" || "$NAT_IDS" == "None" ]]; then
  # Fallback for a NAT created without the tag.
  VPC_ID=$(aws ec2 describe-vpcs --filters Name=tag:Name,Values=rag-vpc --query 'Vpcs[0].VpcId' --output text)
  NAT_IDS=$(aws ec2 describe-nat-gateways \
    --filter Name=vpc-id,Values="$VPC_ID" Name=state,Values=available,pending \
    --query 'NatGateways[].NatGatewayId' --output text)
fi

if [[ -n "${NAT_IDS}" && "$NAT_IDS" != "None" ]]; then
  for NAT_ID in $NAT_IDS; do
    echo "Deleting NAT Gateway $NAT_ID..."
    aws ec2 delete-nat-gateway --nat-gateway-id "$NAT_ID" >/dev/null
    aws ec2 wait nat-gateway-deleted --nat-gateway-ids "$NAT_ID"
    echo "NAT Gateway deleted"
  done
else
  echo "No NAT Gateway to delete"
fi

echo "Releasing unused demo Elastic IPs..."
ALLOCS=$(aws ec2 describe-addresses \
  --filters Name=tag:Name,Values=rag-nat-eip \
  --query 'Addresses[?AssociationId==`null`].AllocationId' --output text)
if [[ -n "${ALLOCS}" && "$ALLOCS" != "None" ]]; then
  for ALLOC in $ALLOCS; do
    aws ec2 release-address --allocation-id "$ALLOC"
    echo "Released $ALLOC"
  done
else
  echo "No unused demo Elastic IPs"
fi

echo
echo "Demo stack is stopped."
aws ecs describe-services --cluster "$CLUSTER" --services rag-api rag-ui \
  --query 'services[].{name:serviceName,running:runningCount}' --output table
echo "Secrets, images, VPC, and empty ECS services were kept."
echo "Start again later with: ./scripts/demo-start.sh"
