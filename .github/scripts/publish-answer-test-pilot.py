"""Publish the reviewed EU answer-test pilot by its immutable OCI digest."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import tarfile
from urllib.error import HTTPError
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


REGISTRY = "https://ghcr.io"
REPOSITORY = "reaxlabs/reax-miner"
MANIFEST = "sha256:c3ff559212b09335c4d7b9f7e13c368d9cdb74d6b0282bbacb8a7ebed825a57c"
ARCHIVE = "sha256:94cd6f2e1153a8da909b7ab8cd168c083b62b0a3dcffede6346cc81a4380a82b"
TAG = "eu-answer-test-pilot-20261210"
TYPE = "application/vnd.oci.image.manifest.v1+json"


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def reviewed_artifact(path):
    if path.stat().st_size != 3166352 or digest(path.read_bytes()) != ARCHIVE:
        raise ValueError("The pilot archive does not match the reviewed bytes")
    with tarfile.open(path, "r:gz") as archive:
        manifest_bytes = archive.extractfile("manifest.json").read()
        if digest(manifest_bytes) != MANIFEST:
            raise ValueError("The pilot manifest does not match the reviewed digest")
        manifest = json.loads(manifest_bytes)
        if manifest["mediaType"] != TYPE:
            raise ValueError("Unexpected pilot manifest media type")
        descriptors = [manifest["config"], *manifest["layers"]]
        blobs = {}
        names = set(archive.getnames()) - {"manifest.json"}
        for descriptor in descriptors:
            identifier = descriptor["digest"]
            name = "blobs/" + identifier.split(":", 1)[1]
            if name in names:
                body = archive.extractfile(name).read()
                if digest(body) != identifier or len(body) != descriptor["size"]:
                    raise ValueError("A pilot blob does not match its OCI descriptor")
                blobs[identifier] = body
                names.remove(name)
        if names or len(blobs) != 5:
            raise ValueError("Unexpected members in the pilot archive")
    return manifest_bytes, [item["digest"] for item in descriptors], blobs


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def publish(manifest, descriptors, blobs, write):
    basic = base64.b64encode(
        f"{os.environ['GITHUB_ACTOR']}:{os.environ['GH_TOKEN']}".encode()
    ).decode()
    opener = build_opener(NoRedirect())
    query = urlencode({"service": "ghcr.io", "scope": f"repository:{REPOSITORY}:pull,push"})
    with opener.open(Request(f"{REGISTRY}/token?{query}", headers={
        "Authorization": "Basic " + basic,
    }), timeout=20) as response:
        headers = {"Authorization": "Bearer " + json.load(response)["token"]}

    def call(method, path, *, data=None, media_type=None, statuses=(200,)):
        url = urljoin(REGISTRY, path)
        parsed = urlsplit(url)
        if f"{parsed.scheme}://{parsed.netloc}" != REGISTRY:
            raise ValueError("Unexpected GHCR upload host")
        request_headers = {**headers, "Accept": TYPE}
        if media_type:
            request_headers["Content-Type"] = media_type
        try:
            response = opener.open(Request(url, data, request_headers, method=method), timeout=45)
        except HTTPError as error:
            if error.code not in statuses:
                raise RuntimeError(f"GHCR {method} returned HTTP {error.code}") from None
            response = error
        with response:
            if response.status not in statuses:
                raise RuntimeError(f"GHCR {method} returned HTTP {response.status}")
            return response.status, response.headers, response.read()

    root = f"/v2/{REPOSITORY}"
    tag_path = f"{root}/manifests/{TAG}"
    present, _, previous = call("GET", tag_path, statuses=(200, 404))
    if present == 200 and digest(previous) != MANIFEST:
        raise RuntimeError("The pilot tag already points to a different digest")
    missing = [
        identifier for identifier in descriptors
        if call("HEAD", f"{root}/blobs/{identifier}", statuses=(200, 302, 307, 404))[0] == 404
    ]
    if set(missing) - blobs.keys():
        raise RuntimeError("GHCR lacks a blob outside the reviewed delta")
    print(f"Verified the pilot manifest and {len(descriptors) - len(missing)} existing GHCR blobs. "
          f"Missing: {len(missing)} blobs and {sum(len(blobs[key]) for key in missing)} bytes.")
    if not write:
        return
    for identifier in missing:
        _, response_headers, _ = call("POST", f"{root}/blobs/uploads/", data=b"", statuses=(202,))
        location = urlsplit(urljoin(REGISTRY, response_headers["Location"]))
        query = urlencode([*parse_qsl(location.query, keep_blank_values=True), ("digest", identifier)])
        upload_url = urlunsplit(location._replace(query=query))
        call("PUT", upload_url, data=blobs[identifier], media_type="application/octet-stream", statuses=(201,))
    if present == 404:
        call("PUT", tag_path, data=manifest, media_type=TYPE, statuses=(201,))
    _, _, installed = call("GET", f"{root}/manifests/{MANIFEST}")
    if digest(installed) != MANIFEST:
        raise RuntimeError("The published pilot manifest differs from the reviewed image")
    print(f"Verified {REPOSITORY}@{MANIFEST}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--verify-archive", action="store_true")
    args = parser.parse_args()
    artifact = reviewed_artifact(args.archive)
    if args.verify_archive:
        print(f"Verified {MANIFEST} and {len(artifact[2])} bundled blobs")
    else:
        publish(*artifact, write=args.publish)
