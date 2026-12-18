"""AWS settings for the ``aws_sigv4`` credential kind: a sandbox's fixed variables and the
hosts an SDK calls."""

from __future__ import annotations

import importlib
import os
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

# The secret a sandbox's AWS SDK signs with. The SDK needs one before it signs, and the
# broker discards the SDK's signature, so this value is a placeholder anyone may read.
AWS_PLACEHOLDER_SECRET = "placeholder-not-a-secret"

# Fixed variables for a sandbox whose AWS credential is an ``aws_sigv4`` stand-in in
# ``AWS_ACCESS_KEY_ID``: the placeholder secret, and instance metadata off, so an SDK's
# credential chain fails at once instead of timing out on an address the sandbox can't
# reach. Add ``AWS_DEFAULT_REGION`` for clients made without a region.
AWS_SANDBOX_ENVIRONMENT: Mapping[str, str] = MappingProxyType(
    {
        "AWS_SECRET_ACCESS_KEY": AWS_PLACEHOLDER_SECRET,
        "AWS_EC2_METADATA_DISABLED": "true",
        # SDKs otherwise upload to S3 with aws-chunked trailing checksums, which the
        # broker can't re-sign; this sends each body as one payload.
        "AWS_REQUEST_CHECKSUM_CALCULATION": "when_required",
    }
)

# Parts of an ``AWS_*`` variable name that carries a credential, as the agent privilege
# probe and the fixed-environment check read them: keys and secrets, session tokens
# (``AWS_SESSION_TOKEN`` and botocore's older ``AWS_SECURITY_TOKEN``), and the container
# and web identity providers' settings. Matching parts rather than names fails closed
# for a variable not listed here.
AWS_CREDENTIAL_VARIABLE_MARKERS = (
    "ACCESS_KEY",
    "SECRET",
    "SESSION_TOKEN",
    "SECURITY_TOKEN",
    "CONTAINER_CREDENTIALS",
    "AUTHORIZATION_TOKEN",
    "WEB_IDENTITY",
)
# Service endpoint settings (``AWS_ENDPOINT_URL_SECRETS_MANAGER`` and the like) name a
# service, not a credential.
AWS_ENDPOINT_VARIABLE_PREFIX = "AWS_ENDPOINT_URL"


def is_aws_credential_variable(name: str) -> bool:
    return (
        name.startswith("AWS_")
        and not name.startswith(AWS_ENDPOINT_VARIABLE_PREFIX)
        and any(marker in name for marker in AWS_CREDENTIAL_VARIABLE_MARKERS)
    )


def aws_endpoint_hosts(
    services: Iterable[str],
    regions: Iterable[str],
    *,
    s3_buckets: Iterable[str] = (),
) -> list[str]:
    """The hosts AWS's SDK sends each service's requests to in each region.

    ``services`` are boto3 client names (``"cloudwatch"``, ``"ce"``, ``"s3"``).

    Hosts come from botocore's own endpoint rules (needs ``cayu[aws]``): one client per
    service and region, made with throwaway credentials, no network call, and any
    configured endpoint override ignored, so the list is AWS's and not this machine's.
    Each bucket in ``s3_buckets`` adds its virtual-hosted name under each S3 host, the
    host an SDK uses for object requests. The result is sorted and has no repeats; a
    global service gives one host for every region.
    """

    try:
        # Imported by name: botocore is optional, and type checks run without it.
        botocore_session: Any = importlib.import_module("botocore.session")
    except ModuleNotFoundError as exc:
        if exc.name is None or not exc.name.startswith("botocore"):
            raise
        raise RuntimeError(
            "aws_endpoint_hosts requires the optional AWS dependencies; install cayu[aws]."
        ) from exc
    # AWS's own hosts, whatever this machine configures: no profile (read from neither
    # the environment nor a config file), no config file, no endpoint overrides, FIPS or
    # dual-stack variants, and no "auto" defaults mode, which asks instance metadata
    # for the region.
    session = botocore_session.Session(session_vars={"profile": (None, None, None, None)})
    session.set_config_variable("config_file", os.devnull)
    session.set_config_variable("ignore_configured_endpoint_urls", True)
    session.set_config_variable("use_fips_endpoint", False)
    session.set_config_variable("use_dualstack_endpoint", False)
    session.set_config_variable("defaults_mode", "legacy")
    buckets = tuple(s3_buckets)
    regions = tuple(regions)
    hosts: set[str] = set()
    for service in services:
        for region in regions:
            client = session.create_client(
                service,
                region_name=region,
                aws_access_key_id="unused",
                aws_secret_access_key="unused",
            )
            host = urlsplit(client.meta.endpoint_url).hostname
            client.close()
            if not host:
                raise ValueError(f"No endpoint host for {service} in {region}.")
            hosts.add(host)
            if service == "s3":
                hosts.update(f"{bucket}.{host}" for bucket in buckets)
    return sorted(hosts)
