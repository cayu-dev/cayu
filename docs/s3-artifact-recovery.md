# Recover an interrupted S3 session upload

Use the same bucket, prefix, region and optional store ID as the application.
The command uses the local AWS identity and direct bucket access. Inspect first.

```sh
cayu artifact reconcile-s3 "$ARTIFACT_ID" --bucket "$BUCKET" --prefix "$PREFIX"
```

A committed artifact has metadata. An interrupted write has a reservation
or leftover content. Absent means neither was found for a known owner and
there is no visible publication. An upload that stopped before it bound its
owner cannot be located by artifact ID alone. Supply `--session-id` to check and repair that session’s gate. Never delete the gate by hand.

Stop every writer for this ID, including retries in other processes. Wait for
their outstanding S3 requests to finish. If you cannot establish this, leave
the reservation in place. Neither a timeout nor a missing metadata object
proves the writer has stopped. Keep writers stopped for the entire repair.

```sh
cayu artifact reconcile-s3 "$ARTIFACT_ID" --bucket "$BUCKET" --prefix "$PREFIX" --writers-stopped
```

The command reports the state it found. With this confirmation it releases
the matching session reservations and removes uncommitted generations of
an interrupted upload. It keeps a committed publication. Inspect again to
verify the result. If S3 is unavailable or an acknowledgement is lost,
the outcome can be uncertain. Retry after service returns. Content without
a matching reservation can be evidence of a failed deletion. Investigate
that deletion separately.

A session listing skips another session's incomplete write. The affected
session can still report the artifact ID and refuse closure. Whole-store
scans omit uploads with active reservations until metadata commits, and
report content without either metadata or a reservation.

## Store configuration

Keep lifecycle expiration off the entire store prefix. Content, ownership
records, pins and gates have separate keys and must stay consistent. Use a
dedicated prefix with list, read, write and delete access. Set `kms_key_id`
and pass the same `--kms-key-id` during repair when using SSE-KMS. The AWS
identity needs permission to generate data keys and decrypt with this key.
See [AWS KMS permissions](https://docs.aws.amazon.com/AmazonS3/latest/userguide/UsingKMSEncryption.html).

Cayu operates on current keys. In a versioned bucket a delete can create
a delete marker and leave previous versions. Object Lock retention or legal
holds can protect versions from permanent deletion. Do not treat a successful
cleanup as proof that historical data has been erased. See [versioned
deletion](https://docs.aws.amazon.com/AmazonS3/latest/userguide/DeletingObjectVersions.html)
and [Object Lock](https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lock.html).

For custom connection and read timeouts, pass an S3 client directly. Keep
writes single-attempt so the store controls reconciliation after an ambiguous
response.

```python
import boto3
from botocore.config import Config
from cayu.artifacts import S3ArtifactStore

config = Config(connect_timeout=5, read_timeout=30, retries={"total_max_attempts": 1})
store = S3ArtifactStore(bucket, prefix=prefix, client=boto3.client("s3", config=config))
state = await store.reconcile_write(artifact_id)
```
