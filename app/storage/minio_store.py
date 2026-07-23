from pathlib import Path
from urllib.parse import urlparse


class MinioObjectStore:
    def __init__(
        self,
        *,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        bucket_name: str,
        secure: bool = False,
    ) -> None:
        try:
            from minio import Minio
        except ModuleNotFoundError as exc:
            raise RuntimeError("The minio package is required for MinIO storage.") from exc

        endpoint = endpoint_url.removeprefix("http://").removeprefix("https://")
        self._client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
        self._bucket_name = bucket_name

    def ensure_bucket(self) -> None:
        if not self._client.bucket_exists(self._bucket_name):
            self._client.make_bucket(self._bucket_name)

    def upload_bytes(self, *, object_name: str, data: bytes, content_type: str) -> str:
        from io import BytesIO

        self.ensure_bucket()
        self._client.put_object(
            self._bucket_name,
            object_name,
            BytesIO(data),
            length=len(data),
            content_type=content_type,
        )
        return f"s3://{self._bucket_name}/{object_name}"

    def upload_file(self, *, object_name: str, path: Path, content_type: str) -> str:
        self.ensure_bucket()
        self._client.fput_object(self._bucket_name, object_name, str(path), content_type=content_type)
        return f"s3://{self._bucket_name}/{object_name}"

    def download_bytes(self, s3_url: str) -> bytes:
        bucket, object_name = parse_s3_url(s3_url)
        response = self._client.get_object(bucket, object_name)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()


def parse_s3_url(s3_url: str) -> tuple[str, str]:
    parsed = urlparse(s3_url)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"Invalid s3 url: {s3_url}")
    return parsed.netloc, parsed.path.lstrip("/")
