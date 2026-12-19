# Security

The offline evaluation reads local CSV and writes a new JSON report. It makes no
network calls and needs no credentials. Use the hash-pinned evaluation lock in
an isolated Python3.13 environment. Dependency metadata checks are not a guarantee
that dependencies are free of vulnerabilities.

Do not load untrusted pickle/joblib files: deserialization can execute code.
The historical model files are not loaded or verified. Local API serving now
requires a newly generated bundle and a separately trusted manifest digest.
The digest binds model bytes, source and dependencies; it does not make an
untrusted pickle safe. Read [the trust boundary](docs/serving.md) before use.
Use loopback binding. The supported containers run as non-root users, mount the
model read-only, drop capabilities and disable Streamlit usage telemetry. These
controls are not authentication: public deployment remains outside this scope.
Container base-image digests and dependency locks need deliberate security updates.
For source-checkout use, install a security-maintained Python3.13 patch release
(at least 3.13.18 as of 27 October2026). Dependency locks do not patch the Python
interpreter or operating system. The containers pin that interpreter update;
known Debian base-package advisory matches remain under review. This is not a
claim that the full image is free of vulnerabilities.

Please use the repository's GitHub **Security → Report a vulnerability** option
when available. If it is unavailable, open an issue requesting a private contact
channel without disclosing exploit details, credentials or private data.

The [v0.1.0 dated security assessment](docs/release-security-0.1.0.md) records
the checked inputs, known Debian matches and supported-scope limitations.

## OpenTelemetry dependency update — 14 November 2026

The v0.1.0 serving lock includes `opentelemetry-api` 1.45.1, affected by
[GHSA-mf5v-w3w3-f6cg](https://github.com/open-telemetry/opentelemetry-python/security/advisories/GHSA-mf5v-w3w3-f6cg).
Version 0.1.1 pins 1.45.2, which limits `traceparent` length before parsing and
removes overlapping regex alternatives. The upstream issue requires untrusted
trace-context input that preserves embedded newlines; this update does not
establish that the maintained Metro routes expose that input path.

Upgrade the source checkout, reinstall its hash-locked requirements and regenerate
the trusted model bundle. Rebuild containers and train in the updated backend
image. See the [migration notes](CHANGELOG.md#011--2026-11-14). The earlier dated
assessment remains historical: this dependency patch does not resolve the
inherited Debian findings or extend support to public deployment.

## Container base refresh — 14 November 2026

The base refresh after v0.1.1 pins official Python image index
`sha256:e48f59cdba69a3cbd9ed2cf0f348d90d45a8d350d98134cf1070bc106ee9ed90`.
Verified amd64/arm64 layer metadata contains APT and libapt-pkg7.0 3.0.4,
which [Debian identifies as fixed for CVE-2026-109518](https://security-tracker.debian.org/tracker/CVE-2026-109518).
The advisory concerns manipulated APT package downloads; the maintained
Dockerfiles and application do not invoke APT. This removes an affected
inherited package version without claiming an exposed Metro exploit.

Both inventories contain 87 Debian binary packages. The only version changes
are those two APT binaries and tzdata 2026e to 2026f. Python 3.13.18, its source
hash and bundled pip 26.2.2 remain unchanged. Metadata inspection for two
architectures is distinct from runtime verification by the Linux container CI.

The dated advisory query still returns 94 Debian source-package matches.
Zlib remains `1:1.3.dfsg+really1.3.1-1` (binary rebuild `+b1`), below Debian's
fixed `1:1.3.dfsg+really1.3.1-1+deb13u1`. In particular,
[CVE-2026-85091](https://security-tracker.debian.org/tracker/CVE-2026-85091)
can follow any failed gzip write; on this older version a subsequent
`gzclearerr` call is required. A nonblocking-only explanation is insufficient.
Native/transitive reachability is not exhaustively established. The tracker
also maps [CVE-2026-76844](https://security-tracker.debian.org/tracker/CVE-2026-76844)
to zlib while describing webpack-dev-middleware; that discrepancy remains
unresolved and is not dismissed. A tracker status of resolved does not mean
the fixed package is installed in this image.

The supported scope remains trusted local reproduction. Further zlib maintenance
is pending; this is not a clean-image or public-service security guarantee.
Published v0.1.1 is unchanged. The refresh is included in
[v0.1.2](CHANGELOG.md#012--2026-11-14); rebuild both services and train a fresh
bundle in the updated backend image before serving.

## Zlib container update — 10 December 2026 (unreleased)

Historical assessment of PR #20. The image was superseded before release;
see the 19 December assessment below for the v0.2.1 pins.

The Dockerfiles now pin official Python image index
`sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7`.
Verified Linux amd64 and arm64 layers contain zlib
`1:1.3.dfsg+really1.3.1-1+deb13u1`, the fixed Debian version for
[CVE-2026-27171](https://security-tracker.debian.org/tracker/CVE-2026-27171)
and [CVE-2026-85091](https://security-tracker.debian.org/tracker/CVE-2026-85091).
This replaces the affected package version; it does not establish that Metro
exposed either vulnerable native call path. Published v0.2.0 retains its old base.

Both inventories still contain 87 Debian binary packages. Seven versions change:
base-files, libc-bin, libc6, libssl3t64, openssl, openssl-provider-legacy and
zlib1g. Python 3.13.18, its source hash, pip 26.2.2 and all application dependency
locks are unchanged. Rebuild both services and train a fresh trusted bundle in
the updated backend image. Metadata inspection for two architectures is separate
from runtime testing; the required container reproduction check must pass before
this update is published.

The 10 December exact-version query returns 104 Debian advisory records for the
candidate, versus 121 for v0.2.0's base: 100 CVE records and four overlapping DSA
records. These are source-package matches, not 104 independently confirmed
application vulnerabilities. No matches were returned for the maintained PyPI
pins, bundled pip or queried CPython source commit; that is not proof of absence.

Known residuals include newer fixed Debian versions of glibc, OpenSSL and
libzstd that are not installed in this candidate. Native and transitive
reachability remains incompletely assessed. Some source-package mappings also
need qualification: the OpenSSL CNA lists only 4.x affected ranges for
[CVE-2026-121481](https://www.cve.org/CVERecord?id=CVE-2026-121481), while
Debian/OSV match the installed 3.5 branch. Treat that disagreement as unresolved,
not as a confirmed affected application or an installed fix.

The earlier zlib mapping for CVE-2026-76844 was
[withdrawn by OSV](https://api.osv.dev/v1/vulns/DEBIAN-CVE-2026-76844) on
24 November and is absent from the current Debian tracker and exact-version
query. Its CNA identifies webpack-dev-middleware. This corrects advisory
attribution; it is not another zlib fix. Earlier dated observations above are
retained as history. Support remains trusted local reproduction, with no
vulnerability-free or public-deployment claim.

## Container security refresh — 19 December 2026

The v0.2.1 Dockerfiles pin official Python image index
`sha256:8babce8949bb000dab731bfbba037feafc24364b72a509d4d7ef925dd4ac8fac`.
Verified Linux amd64 and arm64 layer metadata retain zlib
`1:1.3.dfsg+really1.3.1-1+deb13u1` ([DSA-6613-1](https://security-tracker.debian.org/tracker/DSA-6613-1)).
Eight Debian binary packages change relative to the 10 December image:

| Source | Installed binary version |
| --- | --- |
| glibc (`libc-bin`, `libc6`) | `2.41-12+deb13u6` |
| openssl (`libssl3t64`, `openssl`, `openssl-provider-legacy`) | `3.5.10-1~deb13u1` |
| libzstd (`libzstd1`) | `1.5.7+dfsg-1+deb13u1` |
| shadow (`login.defs`, `passwd`) | `1:4.17.5-0+deb13u1` |

Both inventories contain 87 Debian binary packages. Python 3.13.18, its source
hash, bundled pip 26.2.2 and application dependency locks are unchanged.
The 19 December exact-version query returns 90 Debian CVE source-package
matches (89 tracker-open and one undetermined) and one CPython commit match.
The previous image returns 114 Debian CVE records, five overlapping DSA records
and the same CPython match. The new image removes 24 CVE matches and five
associated DSA records, without introducing a new exact-query match. These
counts are advisory source-package matches; application reachability is not
exhaustively established. The previously documented OpenSSL CVE-2026-121481
provider-range discrepancy persists. Metadata inspection for both architectures
is distinct from runtime reproduction by the required Linux CI.

The CPython match is [CVE-2026-124249](https://www.cve.org/CVERecord?id=CVE-2026-124249),
which concerns cross-domain cookie deletion in a shared cookie jar. The
frontend uses a configured trusted local backend and does not maintain a shared
cross-origin cookie session. Other current upstream Python notices concern
[CLI archive extraction](https://www.cve.org/CVERecord?id=CVE-2026-115791),
[embedded NULs in getaddrinfo](https://www.cve.org/CVERecord?id=CVE-2026-116566),
[cookie attributes](https://www.cve.org/CVERecord?id=CVE-2026-16052) and
[certificate retrieval](https://www.cve.org/CVERecord?id=CVE-2026-19552).
The maintained commands do not expose those operations to arbitrary remote
callers. Affected runtime code remains installed; review upstream patch releases
and use trusted local inputs and endpoints. The version query does not enumerate
all upstream notices. Remaining Debian findings include Perl File::Path and
SQLite FTS5 issues; the maintained API does not accept Perl module names, SQL
statements or databases. Native and transitive exposure remains uncertain.

Rebuild both containers and train a fresh trusted bundle within the updated
backend before serving. v0.2.0 retains the older APT-fixed base. The supported
scope remains trusted local reproduction.
