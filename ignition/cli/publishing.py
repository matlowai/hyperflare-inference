# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Publisher key creation and promotion of prepared development cores."""

from ignition.errors import UsageError


def validate_repository(repository):
    """Accept a portable repository namespace or local recipe name."""
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?', repository) or '..' in repository:
        raise UsageError('export repository must be a portable namespace/repository identifier')


def _embedded_profiles():
    import json
    import flare_heliopause

    return json.loads(flare_heliopause.embedded_publishers())


def convert(args):
    import json
    from pathlib import Path
    from google.protobuf.message import DecodeError
    from ignition.cli.config import Configuration
    from ignition.preparation.core_snapshot import convert as convert_core, payload_form

    configuration = Configuration.load(args.config)
    form = args.form
    output = args.output
    try:
        kind = payload_form(args.core)
        if kind == 'legacy':
            raise UsageError('legacy core format is unsupported; re-export the model with Ignition')
        profiles = _embedded_profiles()
        paths = list(args.publisher_keys)
        development = configuration.path.parent / 'development-publisher.json'
        if development.is_file():
            paths.append(development)
        for path in paths:
            profiles.extend(json.loads(path.expanduser().read_text()))
        if form == 'packed':
            if args.output is None:
                raise UsageError(
                    'packed payload conversion requires --output: it writes one .safetensors file and '
                    'does not use the cache snapshot path')
        if form == 'directory' and args.output is None:
            from ignition.preparation.core_snapshot import payload_convert_cache
            store = payload_convert_cache(
                args.core, configuration.directory('core_cache'),
                profiles=profiles, form=form)
        else:
            store = convert_core(args.core, output, profiles=profiles,
                                    cache=configuration.directory('core_cache'),
                                    form=form)
    except (ValueError, OSError, KeyError, TypeError, DecodeError) as error:
        raise UsageError(str(error)) from error
    if hasattr(store, 'entry'):
        print(f'Converted cache entry: {store.entry_path} ({store.model}/{store.entry})')
    else:
        print(f'Converted core: {output}')
        print(f'Payload form: {store.form}; bytes written: {store.bytes}')


def edit(args):
    from ignition.cli.config import Configuration
    from ignition import development
    from ignition.preparation.core_snapshot import payload_edit, payload_form

    configuration = Configuration.load(args.config)
    try:
        if args.served_model_name is None and args.chat_template is None:
            raise ValueError('edit requires --served-model-name or --chat-template')
        if args.output.exists():
            raise FileExistsError(args.output)
        if payload_form(args.core) == 'legacy':
            raise ValueError('edit supports payload-format cores only')
        template = args.chat_template.read_bytes() if args.chat_template is not None else None
        profiles = _public_profiles(args, configuration)
        publisher = development.publisher(configuration)
        payload_edit(args.core, args.output, publisher=publisher, profiles=profiles,
                     served_model_name=args.served_model_name, chat_template=template)
    except (ValueError, OSError) as error:
        raise UsageError(str(error)) from error
    print(f'Edited development core: {args.output}')
    print(f'Development publisher: {development.profile(configuration, publisher)}')


def keygen(args):
    from ignition.signing import generate, passphrase

    try:
        password = passphrase('New signing-key passphrase: ')
        if password != passphrase('Confirm signing-key passphrase: '):
            raise ValueError('passphrases do not match')
        fingerprint = generate(args.directory, args.name, args.namespace, password)
    except (ValueError, OSError, EOFError) as error:
        raise UsageError(str(error)) from error
    directory = args.directory.expanduser()
    print(f'Encrypted key: {directory / "signing-key.pem"}')
    print(f'Public profile: {directory / "publisher.json"}')
    print(f'SHA-256 fingerprint: {fingerprint}')


def key_password(args):
    from ignition.signing import change_password

    try:
        fingerprint = change_password(args.signing_key)
    except (ValueError, OSError, EOFError) as error:
        raise UsageError(str(error)) from error
    print(f'Updated encrypted key: {args.signing_key.expanduser()}')
    print(f'SHA-256 fingerprint: {fingerprint}')


def _public_profiles(args, configuration):
    import json
    from pathlib import Path
    profiles = _embedded_profiles()
    paths = list(getattr(args, 'publisher_keys', []) or [])
    development = getattr(args, 'development_publisher', None)
    if development is None:
        development = configuration.path.parent / 'development-publisher.json'
    development = Path(development).expanduser()
    if development.is_file():
        paths.append(development)
    for path in paths:
        profiles.extend(json.loads(Path(path).expanduser().read_text()))
    return profiles


def _source_profile(args, configuration):
    """Load the single public profile that authenticates a payload source."""
    import json
    from pathlib import Path
    path = getattr(args, 'development_publisher', None)
    if path is None:
        path = configuration.path.parent / 'development-publisher.json'
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(
            'payload sign requires the source publisher profile; supply '
            '--development-publisher or place development-publisher.json beside the config')
    profiles = json.loads(path.read_text())
    if not isinstance(profiles, list) or len(profiles) != 1:
        raise ValueError('source publisher profile must contain exactly one profile')
    profile = profiles[0]
    namespace = profile.get('namespace') if isinstance(profile, dict) else None
    if not isinstance(namespace, str) or not namespace:
        raise ValueError('source publisher profile must name a nonempty namespace')
    return profile


def _publisher(args, configuration):
    from ignition.preparation.protection import Publisher
    values = configuration.values.get('publishing', {})
    key = getattr(args, 'signing_key', None) or values.get('signing_key')
    namespace = getattr(args, 'namespace', None) or values.get('namespace')
    source = getattr(args, 'official_source', None) or values.get('official_source')
    if not all((key, namespace, source)):
        raise ValueError('publishing requires signing_key, namespace, and official_source')
    return Publisher.load(key, namespace, source)


def _parse_weight_repo(spec: str) -> tuple[str, str]:
    """Parse `[ORG/NAME]@<40-hex-commit>` into `(repository, commit_sha)`."""
    import re
    if '@' not in spec:
        raise UsageError('--weight-repo must be [ORG/NAME]@COMMIT with a 40-character lowercase hex commit SHA')
    repository, commit = spec.rsplit('@', 1)
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise UsageError('--weight-repo commit SHA must be 40 lowercase hex characters')
    if repository:
        if '/' not in repository:
            raise UsageError('--weight-repo repository must be empty or a portable ORG/NAME identifier')
        validate_repository(repository)
    return repository, commit


def _validate_relocate_prefix(prefix: str) -> str:
    """Require a nonempty portable relative companion path prefix without a leading slash."""
    if not isinstance(prefix, str) or not prefix:
        raise UsageError('--prefix must be a nonempty relative companion path prefix')
    if prefix.startswith('/'):
        raise UsageError('--prefix must be a relative companion path prefix without a leading /')
    if '\\' in prefix or '..' in prefix.split('/'):
        raise UsageError('--prefix must be a portable relative companion path prefix')
    return prefix


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
    result = 0
    shift = 0
    length = len(data)
    while offset < length:
        byte = data[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, offset
        shift += 7
        if shift >= 70:
            raise ValueError('malformed protobuf varint in flare.locations')
    raise ValueError('truncated protobuf varint in flare.locations')


def _iter_proto_fields(data: bytes):
    offset = 0
    length = len(data)
    while offset < length:
        tag, offset = _read_varint(data, offset)
        field_number = tag >> 3
        wire_type = tag & 0x07
        if field_number == 0:
            raise ValueError('invalid protobuf field number 0 in flare.locations')
        if wire_type == 0:
            value, offset = _read_varint(data, offset)
        elif wire_type == 1:
            if offset + 8 > length:
                raise ValueError('truncated 64-bit protobuf field in flare.locations')
            value = data[offset:offset + 8]
            offset += 8
        elif wire_type == 2:
            size, offset = _read_varint(data, offset)
            end = offset + size
            if end > length:
                raise ValueError('truncated length-delimited protobuf field in flare.locations')
            value = data[offset:end]
            offset = end
        elif wire_type == 5:
            if offset + 4 > length:
                raise ValueError('truncated 32-bit protobuf field in flare.locations')
            value = data[offset:offset + 4]
            offset += 4
        else:
            raise ValueError(f'unsupported protobuf wire type {wire_type} in flare.locations')
        yield field_number, wire_type, value


def _read_locations_summary(core_path) -> tuple[list[tuple[int, str, str]], list[str]]:
    """Read existing external repository hints and companion file paths from `flare.locations`."""
    from pathlib import Path
    from safetensors import safe_open

    path = Path(core_path)
    primary = path / 'model.safetensors' if path.is_dir() else path
    with safe_open(primary, framework='numpy') as container:
        raw = container.get_tensor('flare.locations').tobytes()

    existing_hints: list[tuple[int, str, str]] = []
    location_files: list[str] = []
    for field_number, wire_type, value in _iter_proto_fields(raw):
        if field_number == 2 and wire_type == 2:
            file_path = ''
            for sub_field, sub_wire, sub_value in _iter_proto_fields(value):
                if sub_field == 2 and sub_wire == 2:
                    file_path = sub_value.decode('utf-8')
            location_files.append(file_path)
        elif field_number == 4 and wire_type == 2:
            hint_id = 0
            repo = ''
            commit_sha = ''
            for sub_field, sub_wire, sub_value in _iter_proto_fields(value):
                if sub_field == 1 and sub_wire == 0:
                    hint_id = sub_value
                elif sub_field == 2 and sub_wire == 2:
                    repo = sub_value.decode('utf-8')
                elif sub_field == 3 and sub_wire == 2:
                    commit_sha = sub_value.decode('utf-8')
            existing_hints.append((hint_id, repo, commit_sha))
    return existing_hints, location_files


def _select_external_hint_id(
    existing_hints: list[tuple[int, str, str]],
    repository: str,
    commit: str,
) -> int:
    """Reuse an identical existing hint id or allocate the next unused positive uint32 id."""
    for existing_id, existing_repo, existing_commit in existing_hints:
        if existing_id > 0 and existing_repo == repository and existing_commit == commit:
            return existing_id
    next_id = max((existing_id for existing_id, _, _ in existing_hints), default=0) + 1
    if next_id > 0xFFFFFFFF:
        raise ValueError('external repository hint id space exhausted')
    return next_id


def relocate_weights(args):
    from google.protobuf.message import DecodeError
    from ignition.preparation.core_snapshot import payload_form, payload_relocate

    try:
        prefix = _validate_relocate_prefix(args.prefix)
        repository, commit = _parse_weight_repo(args.weight_repo)
        if args.output.exists():
            raise FileExistsError(args.output)
        kind = payload_form(args.core)
        if kind != 'directory':
            raise UsageError('relocate-weights supports directory payload cores only')
        existing_hints, location_files = _read_locations_summary(args.core)
        if not any(path and path.startswith(prefix) for path in location_files):
            raise UsageError(f'no companion payloads match --prefix {prefix!r}')
        hint_id = _select_external_hint_id(existing_hints, repository, commit)
        hints = [{'id': hint_id, 'repository': repository, 'commit_sha': commit}]
        result = payload_relocate(
            args.core,
            args.output,
            external_repositories=hints,
            relocate_prefix=prefix,
        )
    except (ValueError, OSError, KeyError, TypeError, DecodeError) as error:
        raise UsageError(str(error)) from error
    target_label = f'{repository}@{commit}' if repository else f'@{commit}'
    print(f'Relocated core: {args.output}')
    print(f'Relocated payloads: {getattr(result, "relocated", 0)} -> {target_label}')


def sign(args):
    from google.protobuf.message import DecodeError
    from ignition.cli.config import Configuration
    from ignition.preparation.core_snapshot import payload_form, payload_promote

    configuration = Configuration.load(args.config)
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        if payload_form(args.core) == 'legacy':
            raise UsageError('legacy core format is unsupported; re-export the model with Ignition')
        publisher = _publisher(args, configuration)
        source_profile = _source_profile(args, configuration)
        # The license describes the checkpoint, not the publisher: the native
        # promotion carries the name and link the export recorded over to the
        # signed core, so the target identity rewrites namespace and key only.
        target = {
            'namespace': publisher.namespace,
            'official_source': publisher.official_source,
            'development': publisher.development,
        }
        result = payload_promote(args.core, args.output, publisher=publisher,
                                 profiles=[source_profile],
                                 accepted=source_profile['namespace'],
                                 target_accepted=publisher.namespace,
                                 target_publisher=target)
    except (ValueError, OSError, EOFError, DecodeError) as error:
        raise UsageError(str(error)) from error
    print(f'Signed core: {args.output}')
    print(f'Payload form: {result.form}; payloads: {getattr(result, "payloads", 0)}')
