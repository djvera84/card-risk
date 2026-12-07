# The server behind https://simulator.danieljvera.com.
#
# One small always-on EC2 instance runs the Streamlit dashboard, listening on localhost only.
# A Cloudflare Tunnel (the cloudflared program on the instance) connects out to Cloudflare, and
# Cloudflare sends visitors down that connection. Nothing connects in: the security group has no
# inbound rules and there is no SSH key. Administration goes through AWS Systems Manager (SSM).
#
#   terraform init -backend-config=backend.hcl && terraform apply
#
# See README.md in this folder for the full steps.

terraform {
  required_version = ">= 1.10"

  # The state lives in a private, versioned S3 bucket, so it does not depend on one laptop.
  # The bucket's name is given at init time from backend.hcl, which is not in the repository:
  #   terraform init -backend-config=backend.hcl
  backend "s3" {}

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = var.project }
  }
}

data "aws_caller_identity" "current" {}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
  filter {
    name   = "default-for-az"
    values = ["true"]
  }
}

# The current Amazon Linux 2023 image for arm64 (Graviton) instances.
data "aws_ssm_parameter" "amazon_linux" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64"
}

locals {
  token_parameter_arn = "arn:aws:ssm:${var.region}:${data.aws_caller_identity.current.account_id}:parameter${var.tunnel_token_parameter}"
}

##### Network: outbound only #####

resource "aws_security_group" "simulator" {
  name        = var.project
  description = "Credit policy simulator: no inbound access, outbound to the web and to Cloudflare"
  vpc_id      = data.aws_vpc.default.id
  tags        = { Name = var.project }
}

# There are deliberately no ingress rules. A security group with none accepts no connections.

resource "aws_vpc_security_group_egress_rule" "https" {
  security_group_id = aws_security_group.simulator.id
  description       = "HTTPS: GitHub, PyPI, package repositories, SSM, Cloudflare"
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  cidr_ipv4         = "0.0.0.0/0"
}

resource "aws_vpc_security_group_egress_rule" "tunnel_quic" {
  security_group_id = aws_security_group.simulator.id
  description       = "Cloudflare Tunnel (QUIC)"
  ip_protocol       = "udp"
  from_port         = 7844
  to_port           = 7844
  cidr_ipv4         = "0.0.0.0/0"
}

resource "aws_vpc_security_group_egress_rule" "tunnel_http2" {
  security_group_id = aws_security_group.simulator.id
  description       = "Cloudflare Tunnel (HTTP/2 fallback)"
  ip_protocol       = "tcp"
  from_port         = 7844
  to_port           = 7844
  cidr_ipv4         = "0.0.0.0/0"
}

##### Permissions: SSM administration, and reading the one tunnel token #####

resource "aws_iam_role" "simulator" {
  name = var.project
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

# What the SSM agent needs for Session Manager and Run Command. This is the AWS managed policy
# AmazonSSMManagedInstanceCore without its permission to read every parameter in the account,
# so the server can read the tunnel token below and no other secret.
resource "aws_iam_role_policy" "ssm_agent" {
  name = "ssm-agent"
  role = aws_iam_role.simulator.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = [
        "ssm:DescribeAssociation",
        "ssm:DescribeDocument",
        "ssm:GetDeployablePatchSnapshotForInstance",
        "ssm:GetDocument",
        "ssm:GetManifest",
        "ssm:ListAssociations",
        "ssm:ListInstanceAssociations",
        "ssm:PutComplianceItems",
        "ssm:PutConfigurePackageResult",
        "ssm:PutInventory",
        "ssm:UpdateAssociationStatus",
        "ssm:UpdateInstanceAssociationStatus",
        "ssm:UpdateInstanceInformation",
        "ssmmessages:CreateControlChannel",
        "ssmmessages:CreateDataChannel",
        "ssmmessages:OpenControlChannel",
        "ssmmessages:OpenDataChannel",
        "ec2messages:AcknowledgeMessage",
        "ec2messages:DeleteMessage",
        "ec2messages:FailMessage",
        "ec2messages:GetEndpoint",
        "ec2messages:GetMessages",
        "ec2messages:SendReply",
      ]
      Resource = "*"
    }]
  })
}

# The tunnel token is a secret. It is stored by store_tunnel_token.sh, not by Terraform, so it
# never appears in these files or in the Terraform state.
resource "aws_iam_role_policy" "tunnel_token" {
  name = "read-tunnel-token"
  role = aws_iam_role.simulator.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = "ssm:GetParameter"
      Resource = local.token_parameter_arn
    }]
  })
}

resource "aws_iam_instance_profile" "simulator" {
  name = var.project
  role = aws_iam_role.simulator.name
}

##### The server #####

resource "aws_instance" "simulator" {
  ami                         = data.aws_ssm_parameter.amazon_linux.value
  instance_type               = var.instance_type
  subnet_id                   = sort(data.aws_subnets.default.ids)[0]
  vpc_security_group_ids      = [aws_security_group.simulator.id]
  iam_instance_profile        = aws_iam_instance_profile.simulator.name
  associate_public_ip_address = true # needed to reach the internet; nothing can connect in

  # First-boot setup. The settings go in as shell variables, followed by bootstrap.sh as is.
  # It is sent gzipped because AWS limits this to 16 KB.
  user_data_base64 = base64gzip(join("\n", [
    "#!/bin/bash",
    "export AWS_REGION='${var.region}'",
    "export TUNNEL_TOKEN_PARAMETER='${var.tunnel_token_parameter}'",
    "export PUBLIC_HOSTNAME='${var.public_hostname}'",
    "export REPOSITORY_URL='${var.repository_url}'",
    "export REPOSITORY_BRANCH='${var.repository_branch}'",
    "export PYTHON_PACKAGE='${var.python_package}'",
    "export WARM_UP_SCRIPT_BASE64='${base64encode(file("${path.module}/warm_up.py"))}'",
    file("${path.module}/bootstrap.sh"),
  ]))
  # The server is only ever set up by its first boot, so a changed setup script means a new server.
  user_data_replace_on_change = true

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required" # IMDSv2 only
    http_put_response_hop_limit = 1
  }

  root_block_device {
    volume_type = "gp3"
    volume_size = var.disk_size_gb
    encrypted   = true
    tags        = { Name = var.project, Project = var.project }
  }

  # T4g instances earn CPU credits while idle and spend them when busy. "unlimited" lets a busy
  # spell run at full speed and bills the extra ($0.04 per vCPU-hour) only if the credits run out.
  credit_specification {
    cpu_credits = "unlimited"
  }

  tags = { Name = var.project }

  lifecycle {
    # A newer Amazon Linux image should not replace a working server. Use `simulator.sh patch`.
    ignore_changes = [ami]
  }
}

# AWS creates the instance's network interface itself, so it gets its Project tag here.
resource "aws_ec2_tag" "network_interface" {
  resource_id = aws_instance.simulator.primary_network_interface_id
  key         = "Project"
  value       = var.project
}
