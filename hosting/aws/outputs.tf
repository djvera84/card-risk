output "instance_id" {
  description = "The server. simulator.sh finds it by its Project tag, so this is for reference."
  value       = aws_instance.simulator.id
}

output "security_group_id" {
  description = "The server's security group. It has no inbound rules."
  value       = aws_security_group.simulator.id
}
