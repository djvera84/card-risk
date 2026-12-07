variable "region" {
  description = "AWS region for the server."
  type        = string
  default     = "us-east-2"
}

variable "project" {
  description = "Name given to every resource, and the value of its Project tag."
  type        = string
  default     = "card-risk-simulator"
}

variable "instance_type" {
  description = "EC2 instance type (arm64). t4g.small has 2 vCPUs and 2 GB of memory."
  type        = string
  default     = "t4g.small"
}

variable "disk_size_gb" {
  description = "Size of the encrypted root disk."
  type        = number
  default     = 20
}

variable "tunnel_token_parameter" {
  description = "Name of the SSM Parameter Store SecureString that holds the Cloudflare Tunnel token."
  type        = string
  default     = "/card-risk-simulator/cloudflare-tunnel-token"
}

variable "public_hostname" {
  description = "The address visitors use. The tunnel only answers for this hostname."
  type        = string
  default     = "simulator.danieljvera.com"
}

variable "repository_url" {
  description = "Public git repository that holds the dashboard."
  type        = string
  default     = "https://github.com/djvera84/card-risk.git"
}

variable "repository_branch" {
  description = "Branch the server runs."
  type        = string
  default     = "main"
}

variable "python_package" {
  description = "Amazon Linux package that provides Python. Its name is also the command, e.g. python3.13."
  type        = string
  default     = "python3.13"
}
