"""Fixed sandbox settings for AWS SDKs under the ``aws_sigv4`` credential kind."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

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
