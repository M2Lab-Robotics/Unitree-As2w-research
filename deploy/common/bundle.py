"""Resolve deployment artifacts and validate DDS isolation before SDK startup."""

from pathlib import Path


def resolve_policy_bundle(policy_or_dir, config=None) -> tuple[Path, Path]:
    policy = Path(policy_or_dir)
    if policy.is_dir():
        policy = policy / "policy.onnx"
    if policy.is_file() and policy.suffix != ".onnx":
        raise ValueError("Expected a policy directory or .onnx file")
    config_path = Path(config) if config is not None else policy.with_name("policy.yaml")
    for path in (policy, config_path, policy.with_suffix(".json")):
        if not path.is_file():
            raise FileNotFoundError(f"Missing policy bundle file: {path}")
    return policy, config_path


def validate_dds_target(interface, hw, *, sim_bridge, domain_id):
    if not isinstance(interface, str) or not interface or interface.strip() != interface:
        raise ValueError("Specify a valid --interface")
    if type(domain_id) is not int:
        raise ValueError("Expected integer --domain-id")
    sim_only = hw.get("sim_only", False)
    if sim_bridge:
        if interface != "lo":
            raise ValueError("--sim-bridge requires --interface lo")
        if domain_id <= 0:
            raise ValueError("--sim-bridge requires a positive non-zero --domain-id")
        if sim_only is not True:
            raise ValueError("--sim-bridge requires a hardware config explicitly marked sim_only: true")
    else:
        if interface == "lo":
            raise ValueError("Physical robot mode requires a physical network interface")
        if domain_id != 0:
            raise ValueError("--domain-id is only configurable with --sim-bridge")
        if sim_only is not False:
            raise ValueError("Refusing sim_only or ambiguous hardware config without --sim-bridge")
