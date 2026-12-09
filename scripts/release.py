#!/usr/bin/env python3
from __future__ import annotations

import base64
import hashlib
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NoReturn

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from version import build_number, next_version

BUNDLE_ID = 'co.swipelab.m3te'
PACKAGE = 'co.swipelab.m3te'
STORES = ('app-store', 'play')
TRACKS = ('internal', 'alpha', 'beta', 'production')
DEFAULT_IDENTITY = 'Apple Distribution: SWIPELAB LTD (7XK732CXMZ)'
NOTES_PATH = ROOT / 'store' / 'release_notes.txt'
REVIEW_NOTES_PATH = ROOT / 'store' / 'appstore' / 'metadata' / 'review_notes.txt'
PLAY_NOTES_LIMIT = 500
REVIEW_NOTES_LIMIT = 4000

APP_STORE_CONNECT_API = 'https://api.appstoreconnect.apple.com'
TOKEN_RENEWAL = 540
PROCESSING_POLL = 30
PROCESSING_LIMIT = 90 * 60
IN_PREPARATION = (
    'PREPARE_FOR_SUBMISSION',
    'DEVELOPER_REJECTED',
    'REJECTED',
    'METADATA_REJECTED',
    'INVALID_BINARY',
)

PLAY_API = 'https://androidpublisher.googleapis.com'
PLAY_SCOPE = 'https://www.googleapis.com/auth/androidpublisher'

USAGE = f'''Usage: python3 scripts/release.py [options] <app-store|play>...

Build and release M3te ({BUNDLE_ID}) to the App Store and Google Play.

Targets:
  app-store  Build and sign an IPA via scripts/build_ipa.sh, verify Info.plist,
             and upload (or validate with --validate) via xcrun altool.
  play       Build and sign an AAB via scripts/build_aab.sh (unless --aab is
             given), upload it to Google Play, attach release notes, and commit.

Common options:
  -h, --help                 Show this help message and exit.
  --version <x.y.z>          Release version (default: next tag via scripts/version.py).
  --build-number <n|next>    Build number / versionCode (default: major*10000+minor*100+patch;
                             "next" queries App Store Connect for the next build number).
  --yes                      Skip interactive confirmation prompts.

App Store options:
  --identity <name>          Codesigning identity (default: {DEFAULT_IDENTITY}).
  --profile <path>           Provisioning profile path (or set M3TE_PROVISIONING_PROFILE).
  --app-store-key <path>     App Store Connect API key named AuthKey_<id>.p8.
  --issuer <uuid>            App Store Connect API issuer ID.
  --validate                 Run xcrun altool --validate-app without uploading.
  --submit                   Wait for TestFlight processing, attach the build, update
                             What's New, set demoAccountRequired=false, enable
                             AFTER_APPROVAL phased release, and submit for App Review.

Google Play options:
  --play-key <path>          Google Play service account JSON key file.
  --keystore <path>          Android upload keystore path (required when building AAB).
  --store-pass <password>    Keystore password.
  --key-alias <alias>        Key alias inside the keystore.
  --key-pass <password>      Key password.
  --track <name>             Play track: internal, alpha, beta, or production (default: production).
  --rollout                  Set Play release status to completed instead of draft.
  --aab <path>               Upload an existing signed AAB instead of building one.
'''

FLAGS = ('--yes', '--validate', '--submit', '--rollout')
VALUE_OPTIONS = (
    '--version',
    '--build-number',
    '--identity',
    '--profile',
    '--app-store-key',
    '--issuer',
    '--play-key',
    '--keystore',
    '--store-pass',
    '--key-alias',
    '--key-pass',
    '--track',
    '--aab',
)


def say(*lines: str) -> None:
    for line in lines:
        print(line, flush=True)


def step(title: str) -> None:
    print(f'\n== {title}', flush=True)


def stop(*lines: str) -> NoReturn:
    for line in lines:
        print(line, file=sys.stderr, flush=True)
    sys.exit(1)


def usage(exit_code: int = 2) -> NoReturn:
    stream = sys.stdout if exit_code == 0 else sys.stderr
    stream.write(USAGE)
    sys.exit(exit_code)


def require_tools(*tools: str) -> None:
    for tool in tools:
        if shutil.which(tool) is None:
            stop(f'{tool} is not on PATH.')


def agree(question: str, yes: bool) -> None:
    if yes:
        say(f'{question} Yes (--yes).')
        return
    sys.stderr.write(f'{question} [y/N] ')
    sys.stderr.flush()
    answer = sys.stdin.readline().strip().lower()
    if answer not in ('y', 'yes'):
        stop('Stopped. No changes were uploaded.')


def parse_args(argv: list[str]) -> tuple[list[str], dict[str, str | None], set[str]]:
    args = list(argv)
    stores: list[str] = []
    options: dict[str, str | None] = {name: None for name in VALUE_OPTIONS}
    options['--track'] = 'production'
    flags: set[str] = set()

    while args:
        arg = args.pop(0)
        if arg in ('-h', '--help'):
            usage(0)
        if arg in FLAGS:
            flags.add(arg)
        elif arg in options:
            if not args:
                stop(f'{arg} requires a value.')
            options[arg] = args.pop(0)
        elif arg.startswith('-'):
            stop(f'Unknown option: {arg}')
        else:
            if arg not in STORES:
                stop(f'Unknown target "{arg}". Use app-store or play.')
            if arg not in stores:
                stores.append(arg)

    if not stores:
        usage(2)

    version = options['--version']
    if version is not None and not re.fullmatch(r'\d+\.\d+\.\d+', version):
        stop(f'Invalid --version "{version}". Use <major>.<minor>.<patch>.')

    build = options['--build-number']
    if build not in (None, 'next') and not re.fullmatch(r'[1-9][0-9]*', build):
        stop(f'Invalid --build-number "{build}". Use a positive integer or "next".')
    if build == 'next' and 'app-store' not in stores:
        stop('--build-number next requires the app-store target.')

    if '--validate' in flags and '--submit' in flags:
        stop('Cannot combine --validate and --submit.')
    if ('--validate' in flags or '--submit' in flags) and 'app-store' not in stores:
        stop('--validate and --submit apply only to app-store.')
    if '--rollout' in flags and 'play' not in stores:
        stop('--rollout applies only to play.')
    if options['--track'] not in TRACKS:
        stop(f'Invalid --track "{options["--track"]}". Use one of: {", ".join(TRACKS)}.')

    return stores, options, flags


def read_release_notes(require_play_limit: bool) -> str:
    notes = NOTES_PATH.read_text(encoding='utf-8').strip() if NOTES_PATH.is_file() else ''
    if not notes:
        stop(f'{NOTES_PATH.relative_to(ROOT)} is missing or empty.')
    if require_play_limit and len(notes) > PLAY_NOTES_LIMIT:
        stop(
            f'{NOTES_PATH.relative_to(ROOT)} has {len(notes)} characters. '
            f'Google Play allows at most {PLAY_NOTES_LIMIT}.'
        )
    return notes


def read_review_notes() -> str:
    if REVIEW_NOTES_PATH.is_file():
        text = REVIEW_NOTES_PATH.read_text(encoding='utf-8').strip()
        if text:
            return text[:REVIEW_NOTES_LIMIT]
    return (
        'No account or login is required. Install and launch the app to play '
        'immediately. All 15 levels and local progress run offline on device.'
    )


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode('ascii')


def openssl_sign(pem: Path, data: bytes, label: str) -> bytes:
    signed = subprocess.run(
        ['openssl', 'dgst', '-sha256', '-sign', str(pem)],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if signed.returncode != 0:
        detail = signed.stderr.decode(errors='replace').strip()
        stop(f'openssl failed to sign {label}: {detail}')
    return signed.stdout


def fetch(
    method: str,
    url: str,
    token: str | None,
    body: bytes | None = None,
    content_type: str = 'application/json',
) -> dict:
    headers = {'Content-Type': content_type}
    if token is not None:
        headers['Authorization'] = f'Bearer {token}'
    request = urllib.request.Request(url, body, headers, method=method)
    try:
        with urllib.request.urlopen(request) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        stop(f'{method} {url} returned HTTP {error.code}:', error.read().decode(errors='replace'))
    except urllib.error.URLError as error:
        stop(f'{method} {url} failed: {error.reason}')
    return json.loads(raw) if raw else {}


@dataclass(frozen=True)
class AppStoreKey:
    file: Path
    id: str
    issuer: str


def load_app_store_key(key_arg: str | None, issuer_arg: str | None) -> AppStoreKey:
    key_raw = key_arg or os.environ.get('APP_STORE_KEY') or os.environ.get('ASC_KEY_PATH')
    issuer = issuer_arg or os.environ.get('APP_STORE_ISSUER') or os.environ.get('ASC_ISSUER')
    if not key_raw:
        stop('Pass --app-store-key <AuthKey_<id>.p8> or set APP_STORE_KEY.')
    if not issuer:
        stop('Pass --issuer <uuid> or set APP_STORE_ISSUER.')
    key_path = Path(key_raw).expanduser().resolve()
    match = re.fullmatch(r'AuthKey_([A-Z0-9]{10})\.p8', key_path.name)
    if match is None:
        stop(f'{key_path} must be named AuthKey_<10-char-key-id>.p8.')
    if not key_path.is_file():
        stop(f'App Store Connect key file not found: {key_path}')
    return AppStoreKey(key_path, match.group(1), issuer)


def es256(key: AppStoreKey, data: bytes) -> bytes:
    der = openssl_sign(key.file, data, 'the App Store Connect token')
    # P-256 DER signature: 0x30 <len> 0x02 <r_len> <r> 0x02 <s_len> <s>.
    r_len = der[3]
    r_end = 4 + r_len
    s_len = der[r_end + 1]
    r = der[4:r_end]
    s = der[r_end + 2 : r_end + 2 + s_len]
    return int.from_bytes(r, 'big').to_bytes(32, 'big') + int.from_bytes(s, 'big').to_bytes(32, 'big')


def app_store_token(key: AppStoreKey) -> str:
    now = int(time.time())
    header = {'alg': 'ES256', 'kid': key.id, 'typ': 'JWT'}
    claims = {'iss': key.issuer, 'iat': now, 'exp': now + 600, 'aud': 'appstoreconnect-v1'}
    unsigned = '.'.join(b64url(json.dumps(part, separators=(',', ':')).encode()) for part in (header, claims))
    return f'{unsigned}.{b64url(es256(key, unsigned.encode()))}'


class AppStoreConnect:
    def __init__(self, key: AppStoreKey):
        self.key = key
        self.token: str | None = None
        self.signed = 0.0

    def call(self, method: str, url: str, body: dict | None = None) -> dict:
        if self.token is None or time.monotonic() - self.signed > TOKEN_RENEWAL:
            self.signed = time.monotonic()
            self.token = app_store_token(self.key)
        full_url = f'{APP_STORE_CONNECT_API}{url}' if url.startswith('/') else url
        payload = None if body is None else json.dumps(body).encode()
        return fetch(method, full_url, self.token, payload)

    def app(self, bundle_id: str) -> str:
        query = urllib.parse.urlencode({'filter[bundleId]': bundle_id, 'fields[apps]': 'bundleId'})
        apps = self.call('GET', f'/v1/apps?{query}')['data']
        app_id = next((a['id'] for a in apps if a['attributes']['bundleId'] == bundle_id), None)
        if app_id is None:
            stop(f'App Store Connect holds no app with bundle ID {bundle_id} for key {self.key.id}.')
        return app_id


def next_asc_build(connect: AppStoreConnect, app_id: str, version: str, base_build: str) -> str:
    step(f'Build number: {BUNDLE_ID} {version}')
    held: list[int] = []
    query = urllib.parse.urlencode({
        'filter[app]': app_id,
        'filter[preReleaseVersion.version]': version,
        'fields[builds]': 'version',
        'limit': 200,
    })
    url: str | None = f'/v1/builds?{query}'
    while url is not None:
        page = connect.call('GET', url)
        for item in page['data']:
            raw = str(item['attributes']['version'])
            if raw.isdigit():
                held.append(int(raw))
        url = page.get('links', {}).get('next')
    chosen = max([int(base_build), *(n + 1 for n in held)])
    say(
        f'Highest existing build for {version} is {max(held)}.' if held else f'No existing builds for {version}.',
        f'Using build number {chosen}.',
    )
    return str(chosen)


def wait_processed_build(connect: AppStoreConnect, app_id: str, version: str, build: str) -> str:
    say(f'Waiting for App Store Connect to process {version} ({build}).')
    query = urllib.parse.urlencode({
        'filter[app]': app_id,
        'filter[preReleaseVersion.version]': version,
        'filter[version]': build,
        'fields[builds]': 'processingState',
    })
    deadline = time.monotonic() + PROCESSING_LIMIT
    while True:
        found = connect.call('GET', f'/v1/builds?{query}')['data']
        state = found[0]['attributes']['processingState'] if found else None
        if state == 'VALID':
            say(f'App Store Connect processed {version} ({build}).')
            return found[0]['id']
        if state in ('FAILED', 'INVALID'):
            stop(f'App Store Connect rejected {version} ({build}) with state {state}.')
        if time.monotonic() > deadline:
            stop(f'Timed out after {PROCESSING_LIMIT // 60} minutes waiting for {version} ({build}).')
        time.sleep(PROCESSING_POLL)


def prepare_app_store_version(connect: AppStoreConnect, app_id: str, version: str) -> str:
    query = urllib.parse.urlencode({
        'filter[platform]': 'IOS',
        'filter[appVersionState]': ','.join(IN_PREPARATION),
        'fields[appStoreVersions]': 'versionString,appVersionState',
    })
    held = connect.call('GET', f'/v1/apps/{app_id}/appStoreVersions?{query}')['data']
    attributes = {'versionString': version, 'releaseType': 'AFTER_APPROVAL'}
    if not held:
        created = connect.call('POST', '/v1/appStoreVersions', {
            'data': {
                'type': 'appStoreVersions',
                'attributes': {'platform': 'IOS', **attributes},
                'relationships': {'app': {'data': {'type': 'apps', 'id': app_id}}},
            }
        })
        say(f'Created App Store version {version}.')
        return created['data']['id']
    existing = held[0]
    connect.call('PATCH', f'/v1/appStoreVersions/{existing["id"]}', {
        'data': {'type': 'appStoreVersions', 'id': existing['id'], 'attributes': attributes}
    })
    say(
        f'Updated App Store version {existing["attributes"]["versionString"]} '
        f'({existing["attributes"]["appVersionState"]}) to {version}.'
    )
    return existing['id']


def submit_app_store(connect: AppStoreConnect, app_id: str, version: str, build: str, notes: str) -> None:
    step(f'App Review: {version} ({build})')
    build_id = wait_processed_build(connect, app_id, version, build)
    version_id = prepare_app_store_version(connect, app_id, version)
    of_version = {'appStoreVersion': {'data': {'type': 'appStoreVersions', 'id': version_id}}}

    connect.call(
        'PATCH',
        f'/v1/appStoreVersions/{version_id}/relationships/build',
        {'data': {'type': 'builds', 'id': build_id}},
    )

    loc_query = urllib.parse.urlencode({'fields[appStoreVersionLocalizations]': 'locale', 'limit': 200})
    localizations = connect.call(
        'GET', f'/v1/appStoreVersions/{version_id}/appStoreVersionLocalizations?{loc_query}'
    )['data']
    for loc in localizations:
        connect.call('PATCH', f'/v1/appStoreVersionLocalizations/{loc["id"]}', {
            'data': {
                'type': 'appStoreVersionLocalizations',
                'id': loc['id'],
                'attributes': {'whatsNew': notes},
            }
        })

    rels = connect.call(
        'GET', f'/v1/appStoreVersions/{version_id}?include=appStoreReviewDetail,appStoreVersionPhasedRelease'
    )['data']['relationships']

    review_attrs = {
        'demoAccountRequired': False,
        'notes': read_review_notes(),
    }
    detail = rels['appStoreReviewDetail']['data']
    if detail is None:
        connect.call('POST', '/v1/appStoreReviewDetails', {
            'data': {'type': 'appStoreReviewDetails', 'attributes': review_attrs, 'relationships': of_version}
        })
    else:
        connect.call('PATCH', f'/v1/appStoreReviewDetails/{detail["id"]}', {
            'data': {'type': 'appStoreReviewDetails', 'id': detail['id'], 'attributes': review_attrs}
        })

    if rels['appStoreVersionPhasedRelease']['data'] is None:
        connect.call('POST', '/v1/appStoreVersionPhasedReleases', {
            'data': {
                'type': 'appStoreVersionPhasedReleases',
                'attributes': {'phasedReleaseState': 'INACTIVE'},
                'relationships': of_version,
            }
        })

    sub_query = urllib.parse.urlencode({
        'filter[app]': app_id,
        'filter[platform]': 'IOS',
        'filter[state]': 'READY_FOR_REVIEW',
    })
    drafts = connect.call('GET', f'/v1/reviewSubmissions?{sub_query}')['data']
    if drafts:
        submission_id = drafts[0]['id']
        existing_items = connect.call(
            'GET', f'/v1/reviewSubmissions/{submission_id}/items?fields[reviewSubmissionItems]=appStoreVersion&limit=200'
        )['data']
        attached = any(
            (item.get('relationships', {}).get('appStoreVersion', {}).get('data') or {}).get('id') == version_id
            for item in existing_items
        )
    else:
        submission_id = connect.call('POST', '/v1/reviewSubmissions', {
            'data': {
                'type': 'reviewSubmissions',
                'attributes': {'platform': 'IOS'},
                'relationships': {'app': {'data': {'type': 'apps', 'id': app_id}}},
            }
        })['data']['id']
        attached = False

    if not attached:
        connect.call('POST', '/v1/reviewSubmissionItems', {
            'data': {
                'type': 'reviewSubmissionItems',
                'relationships': {
                    'reviewSubmission': {'data': {'type': 'reviewSubmissions', 'id': submission_id}},
                    **of_version,
                },
            }
        })

    connect.call('PATCH', f'/v1/reviewSubmissions/{submission_id}', {
        'data': {'type': 'reviewSubmissions', 'id': submission_id, 'attributes': {'submitted': True}}
    })
    say(f'Submitted {version} ({build}) for App Review with phased release after approval.')


def verify_ipa_plist(ipa: Path, version: str, build: str) -> None:
    with zipfile.ZipFile(ipa) as archive:
        matches = [n for n in archive.namelist() if re.fullmatch(r'Payload/[^/]+\.app/Info\.plist', n)]
        if not matches:
            stop(f'{ipa} contains no Payload/*.app/Info.plist.')
        info = plistlib.loads(archive.read(matches[0]))
    got = (
        info.get('CFBundleIdentifier'),
        info.get('CFBundleShortVersionString'),
        info.get('CFBundleVersion'),
    )
    if got != (BUNDLE_ID, version, build):
        stop(f'{ipa} Info.plist has {got}, expected {(BUNDLE_ID, version, build)}.')


def prepare_app_store(
    version: str,
    build: str,
    options: dict[str, str | None],
    flags: set[str],
    notes: str,
    connect: AppStoreConnect | None = None,
    app_id: str | None = None,
) -> Callable[[], None]:
    require_tools('xcrun')
    validate_only = '--validate' in flags
    do_submit = '--submit' in flags
    yes = '--yes' in flags
    key = load_app_store_key(options['--app-store-key'], options['--issuer'])
    identity = options['--identity'] or os.environ.get('M3TE_CODESIGN_IDENTITY') or DEFAULT_IDENTITY
    profile_raw = options['--profile'] or os.environ.get('M3TE_PROVISIONING_PROFILE')
    if not profile_raw:
        stop('Pass --profile <.mobileprovision> or set M3TE_PROVISIONING_PROFILE.')
    profile = Path(profile_raw).expanduser().resolve()
    if not profile.is_file():
        stop(f'Provisioning profile not found: {profile}')

    if do_submit and connect is None:
        require_tools('openssl')
        connect = AppStoreConnect(key)
        app_id = connect.app(BUNDLE_ID)

    def execute() -> None:
        with tempfile.TemporaryDirectory(prefix='m3te-ipa-') as tmp:
            ipa = Path(tmp) / f'M3te-{version}-{build}.ipa'
            step(f'Build IPA: {BUNDLE_ID} {version} ({build})')
            cmd = [
                'bash',
                str(SCRIPT_DIR / 'build_ipa.sh'),
                '--identity', identity,
                '--profile', str(profile),
                '--version', version,
                '--build', build,
                '--out', str(ipa),
            ]
            status = subprocess.run(cmd, cwd=ROOT).returncode
            if status != 0:
                stop(f'scripts/build_ipa.sh failed with exit code {status}.')
            verify_ipa_plist(ipa, version, build)

            step('App Store Connect')
            say(
                f'IPA: {ipa.name} ({BUNDLE_ID} {version} build {build})',
                f'API key: {key.id} (issuer {key.issuer})',
                'Mode: validate only.' if validate_only else (
                    'Mode: upload and submit for App Review with phased release after approval.'
                    if do_submit else 'Mode: upload to TestFlight.'
                ),
            )

            if validate_only:
                altool_cmd = [
                    'xcrun', 'altool', '--validate-app', str(ipa), '-t', 'ios',
                    '--api-key', key.id, '--api-issuer', key.issuer, '--p8-file-path', str(key.file),
                ]
                status = subprocess.run(altool_cmd, cwd=ROOT).returncode
                if status != 0:
                    stop(f'xcrun altool --validate-app failed with exit code {status}.')
                say('App Store Connect validated the IPA.')
                return

            question = (
                'Upload to App Store Connect and submit for App Review?'
                if do_submit else 'Upload to App Store Connect (TestFlight)?'
            )
            agree(question, yes)
            altool_cmd = [
                'xcrun', 'altool', '--upload-app', '-f', str(ipa), '-t', 'ios',
                '--api-key', key.id, '--api-issuer', key.issuer, '--p8-file-path', str(key.file),
            ]
            status = subprocess.run(altool_cmd, cwd=ROOT).returncode
            if status != 0:
                stop(f'xcrun altool --upload-app failed with exit code {status}.')

            if not do_submit:
                say('Uploaded to App Store Connect. The build appears in TestFlight after processing.')
                return

            assert connect is not None and app_id is not None
            submit_app_store(connect, app_id, version, build, notes)

    return execute


def rs256(private_key: str, data: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as directory:
        pem = Path(directory) / 'key.pem'
        pem.touch(mode=0o600)
        pem.write_text(private_key, encoding='utf-8')
        return openssl_sign(pem, data, 'the Google Play token request')


def play_access_token(key: dict) -> str:
    now = int(time.time())
    header = {'alg': 'RS256', 'typ': 'JWT'}
    claims = {
        'iss': key['client_email'],
        'scope': PLAY_SCOPE,
        'aud': key['token_uri'],
        'iat': now,
        'exp': now + 3600,
    }
    unsigned = '.'.join(b64url(json.dumps(part, separators=(',', ':')).encode()) for part in (header, claims))
    assertion = f'{unsigned}.{b64url(rs256(key["private_key"], unsigned.encode()))}'
    body = urllib.parse.urlencode({
        'grant_type': 'urn:ietf:params:oauth:grant-type:jwt-bearer',
        'assertion': assertion,
    }).encode()
    return fetch('POST', key['token_uri'], None, body, 'application/x-www-form-urlencoded')['access_token']


def prepare_play(
    version: str,
    build: str,
    options: dict[str, str | None],
    flags: set[str],
    notes: str,
) -> Callable[[], None]:
    require_tools('openssl')
    yes = '--yes' in flags
    rollout = '--rollout' in flags
    track = options['--track'] or 'production'

    play_key_raw = options['--play-key'] or os.environ.get('M3TE_PLAY_KEY') or os.environ.get('PLAY_KEY')
    if not play_key_raw:
        stop('Pass --play-key <service-account.json> or set M3TE_PLAY_KEY.')
    play_key_path = Path(play_key_raw).expanduser().resolve()
    if not play_key_path.is_file():
        stop(f'Google Play service account key not found: {play_key_path}')
    service_key = json.loads(play_key_path.read_text(encoding='utf-8'))

    prebuilt_aab = Path(options['--aab']).expanduser().resolve() if options['--aab'] else None
    if prebuilt_aab is not None:
        if not prebuilt_aab.is_file():
            stop(f'AAB file not found: {prebuilt_aab}')
        keystore = store_pass = key_alias = key_pass = None
    else:
        keystore_raw = options['--keystore'] or os.environ.get('M3TE_UPLOAD_KEYSTORE')
        store_pass = options['--store-pass'] or os.environ.get('M3TE_UPLOAD_STORE_PASSWORD')
        key_alias = options['--key-alias'] or os.environ.get('M3TE_UPLOAD_KEY_ALIAS')
        key_pass = options['--key-pass'] or os.environ.get('M3TE_UPLOAD_KEY_PASSWORD')
        if not (keystore_raw and store_pass and key_alias and key_pass):
            stop('Building a Play AAB requires --keystore, --store-pass, --key-alias, and --key-pass (or --aab).')
        keystore = Path(keystore_raw).expanduser().resolve()
        if not keystore.is_file():
            stop(f'Upload keystore not found: {keystore}')

    def execute() -> None:
        with tempfile.TemporaryDirectory(prefix='m3te-aab-') as tmp:
            if prebuilt_aab is not None:
                aab_path = prebuilt_aab
            else:
                aab_path = Path(tmp) / f'm3te-{version}-{build}.aab'
                step(f'Build AAB: {PACKAGE} {version} ({build})')
                assert keystore and store_pass and key_alias and key_pass
                cmd = [
                    'bash',
                    str(SCRIPT_DIR / 'build_aab.sh'),
                    '--version', version,
                    '--build', build,
                    '--out', str(aab_path),
                    '--keystore', str(keystore),
                    '--key-alias', key_alias,
                ]
                build_env = os.environ.copy()
                build_env['M3TE_KEYSTORE_PASS'] = store_pass
                build_env['M3TE_KEY_PASS'] = key_pass
                status = subprocess.run(cmd, cwd=ROOT, env=build_env).returncode
                if status != 0:
                    stop(f'scripts/build_aab.sh failed with exit code {status}.')

            bundle = aab_path.read_bytes()
            sha256 = hashlib.sha256(bundle).hexdigest()
            release_status = 'completed' if rollout else 'draft'

            step('Google Play')
            say(
                f'AAB: {aab_path.name} (sha256 {sha256})',
                f'Release: {version} (versionCode {build}) on track "{track}" as {release_status}.',
                f'Service account: {service_key["client_email"]}',
            )
            agree(
                f'Upload to Google Play ({track}, {release_status})?',
                yes,
            )

            token = play_access_token(service_key)
            edits_url = f'{PLAY_API}/androidpublisher/v3/applications/{PACKAGE}/edits'
            edit_id = fetch('POST', edits_url, token)['id']
            try:
                upload_url = (
                    f'{PLAY_API}/upload/androidpublisher/v3/applications/{PACKAGE}'
                    f'/edits/{edit_id}/bundles?uploadType=media'
                )
                uploaded = fetch('POST', upload_url, token, bundle, 'application/octet-stream')
                if (uploaded.get('versionCode'), uploaded.get('sha256')) != (int(build), sha256):
                    stop(
                        f'Google Play received versionCode {uploaded.get("versionCode")} '
                        f'with sha256 {uploaded.get("sha256")}, expected {build} with {sha256}.'
                    )
                details = fetch('GET', f'{edits_url}/{edit_id}/details', token)
                language = details.get('defaultLanguage') or 'en-US'
                release = {
                    'name': version,
                    'versionCodes': [build],
                    'status': release_status,
                    'releaseNotes': [{'language': language, 'text': notes}],
                }
                fetch(
                    'PUT',
                    f'{edits_url}/{edit_id}/tracks/{track}',
                    token,
                    json.dumps({'track': track, 'releases': [release]}).encode(),
                )
                fetch(
                    'POST',
                    f'{edits_url}/{edit_id}:commit?changesInReviewBehavior=ERROR_IF_IN_REVIEW',
                    token,
                )
            except BaseException:
                try:
                    fetch('DELETE', f'{edits_url}/{edit_id}', token)
                    say(f'Deleted failed Google Play edit {edit_id}.')
                except BaseException:
                    pass
                raise

            say(
                f'Committed {release_status} release {version} (versionCode {build}) '
                f'to Google Play track "{track}".'
            )

    return execute


def resolve_sx() -> str:
    raw = os.environ.get('SX') or 'sx'
    if '/' in raw:
        path = Path(raw).expanduser().resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            stop(f'sx binary not found or not executable: {path}')
        return str(path)
    found = shutil.which(raw)
    if found is None:
        stop(f'{raw} is not on PATH. Set SX=/path/to/sx.')
    return found


def run_release_gates(stores: list[str]) -> None:
    sx = resolve_sx()
    step('Release gate: unit and interactivity tests')
    test_cmd = [sx, 'test', '--opt', 'default', '--no-cache', 'tests/']
    status = subprocess.run(test_cmd, cwd=ROOT).returncode
    if status != 0:
        stop(f'Release blocked: sx test failed with exit code {status}.')

    if 'app-store' in stores:
        require_tools('xcrun', 'xcodebuild')
        step('Release gate: live iOS Simulator touch smoke test')
        smoke_env = os.environ.copy()
        smoke_env['SX'] = sx
        smoke_cmd = ['bash', str(SCRIPT_DIR / 'smoke_touch_ios_sim.sh')]
        status = subprocess.run(smoke_cmd, cwd=ROOT, env=smoke_env).returncode
        if status != 0:
            stop(f'Release blocked: live iOS Simulator touch smoke test failed with exit code {status}.')


def main() -> None:
    stores, options, flags = parse_args(sys.argv[1:])
    notes = read_release_notes(require_play_limit='play' in stores)

    if options['--version'] is None:
        version, code = next_version()
        build = str(code)
    else:
        version = options['--version']
        build = str(build_number(version))

    connect: AppStoreConnect | None = None
    app_id: str | None = None
    explicit_build = options['--build-number']
    if explicit_build == 'next':
        require_tools('openssl')
        key = load_app_store_key(options['--app-store-key'], options['--issuer'])
        connect = AppStoreConnect(key)
        app_id = connect.app(BUNDLE_ID)
        build = next_asc_build(connect, app_id, version, build)
    elif explicit_build is not None:
        build = explicit_build

    actions: list[Callable[[], None]] = []
    if 'app-store' in stores:
        actions.append(prepare_app_store(version, build, options, flags, notes, connect=connect, app_id=app_id))
    if 'play' in stores:
        actions.append(prepare_play(version, build, options, flags, notes))

    run_release_gates(stores)

    for action in actions:
        action()


if __name__ == '__main__':
    main()
