"""Independent, read-only, single-member SAS XPORT V5 decoder (SAS TS-140).

No pandas, NumPy, ReadStat, or copying of their float-conversion implementations.
Scope intentionally restricted to this public release: 140-byte descriptors,
numeric width 8; reject unsupported layouts. SAS missing tags retained separately.
"""
import math
import struct
from collections import Counter


def ibm64(raw):
    if len(raw) != 8:
        raise ValueError('Expected eight-byte IBM float')
    if raw[0] in b'._ABCDEFGHIJKLMNOPQRSTUVWXYZ' and raw[1:] == b'\0'*7:
        return math.nan, chr(raw[0])
    mantissa = int.from_bytes(raw[1:], 'big')
    if mantissa == 0:
        return 0.0, None
    sign = -1 if raw[0] & 128 else 1
    return sign * math.ldexp(mantissa, 4*((raw[0] & 127)-64)-56), None


def read_xpt_independent(path, expected_member=None):
    """Fully decode the *one-member* 80-byte SAS XPORT V5 files we expect.

    Structural checks are intentionally independent of the pyreadstat and pandas
    decoders. This is a scoped integrity/format check, not a general XPORT reader:
    numeric widths other than eight and non-V5 members are rejected explicitly.
    A checked checksum and external CDC evidence are still needed to identify
    otherwise well-formed but incomplete or substituted datasets.
    """
    b = path.read_bytes()
    if len(b) < 800 or len(b) % 80:
        raise ValueError('Truncated or non-80-byte-aligned XPORT file')
    if not b.startswith(b'HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!'):
        raise ValueError('Invalid XPORT V5 library header')
    if not b[240:320].startswith(b'HEADER RECORD*******MEMBER  HEADER RECORD!!!!!!!'):
        raise ValueError('Missing member header')
    try:
        descriptor_size = int(b[315:318])
    except ValueError as exc:
        raise ValueError('Invalid NAMESTR descriptor size') from exc
    if descriptor_size != 140:
        raise ValueError('Only 140-byte NAMESTR supported')
    if not b[320:400].startswith(b'HEADER RECORD*******DSCRPTR HEADER RECORD!!!!!!!'):
        raise ValueError('Missing descriptor header')
                                                                             
                                                    
    if b[400:408] != b'SAS     ' or b[416:424] != b'SASDATA ':
        raise ValueError('Invalid XPORT SASDATA member description')
    try:
        member = b[408:416].decode('ascii').strip()
    except UnicodeError as exc:
        raise ValueError('Non-ASCII member name') from exc
    if not member or (expected_member is not None and member != expected_member):
        raise ValueError(f'Unexpected XPORT dataset member {member!r}; expected {expected_member!r}')
    if not b[560:640].startswith(b'HEADER RECORD*******NAMESTR HEADER RECORD!!!!!!!'):
        raise ValueError('Missing NAMESTR header')
    try:
        nvar = int(b[614:618])
    except ValueError as exc:
        raise ValueError('Invalid NAMESTR variable count') from exc
    if nvar < 1 or nvar > 9999:
        raise ValueError('Invalid NAMESTR variable count')
    descriptors_end = 640 + nvar * 140
    obs = 640 + ((nvar * 140 + 79) // 80) * 80
    if obs + 80 > len(b):
        raise ValueError('Truncated NAMESTR descriptors or observation header')
    if b[descriptors_end:obs] != b' ' * (obs - descriptors_end):
        raise ValueError('Non-blank NAMESTR padding')
    fields = []
    names = set()
    next_offset = 0
    for j in range(nvar):
        d = b[640+j*140:640+(j+1)*140]
        typ, hfun, width, number = struct.unpack('>hhhh', d[:8])
        pos = struct.unpack('>i', d[84:88])[0]
        try:
            name = d[8:16].decode('ascii').strip()
            label = d[16:56].decode('cp1252').strip()
        except UnicodeError as exc:
            raise ValueError(f'Invalid descriptor text at variable {j+1}') from exc
        if not name or not (name[0].isalpha() or name[0] == '_') or not all(
            c.isascii() and (c.isalnum() or c == '_') for c in name
        ):
            raise ValueError(f'Invalid variable name at descriptor {j+1}: {name!r}')
        if name.upper() in names:
            raise ValueError(f'Duplicate XPORT variable name: {name}')
        names.add(name.upper())
        if number != j+1 or hfun != 0:
            raise ValueError(f'Invalid descriptor sequence/hash at variable {name}')
        if typ not in (1, 2) or (typ == 1 and width != 8) or (typ == 2 and not 1 <= width <= 200):
            raise ValueError(f'Unsupported XPORT type/width at {name}')
        if pos != next_offset:
            raise ValueError(f'Non-contiguous descriptor offsets at {name}')
        next_offset += width
        fields.append(dict(name=name, label=label,
                           kind='numeric' if typ == 1 else 'character',
                           width=width, offset=pos))
    obs_header = b[obs:obs+80]
    obs_prefix = b'HEADER RECORD*******OBS     HEADER RECORD!!!!!!!'
    if not obs_header.startswith(obs_prefix):
        raise ValueError('Missing observation header')
    if any(c not in b'0 ' for c in obs_header[len(obs_prefix):]):
        raise ValueError('Malformed observation header')
    payload = b[obs+80:]
    values = {f['name']: [] for f in fields}
    tags = {f['name']: Counter() for f in fields if f['kind'] == 'numeric'}
    width = next_offset
    pos = 0
    while pos + width <= len(payload):
        rec = payload[pos:pos+width]
        if rec == b' ' * width:
            if len(payload) - pos < 80:
                break                                                    
                                                                             
                                                                           
            raise ValueError('Invalid trailing bytes: excess blank observation/trailer')
        for f in fields:
            raw = rec[f['offset']:f['offset']+f['width']]
            if f['kind'] == 'numeric':
                value, tag = ibm64(raw)
                if tag is not None:
                    tags[f['name']][tag] += 1
            else:
                value = raw.decode('cp1252').rstrip(' ')
            values[f['name']].append(value)
        pos += width
    remainder = payload[pos:]
    if len(remainder) >= 80 or remainder != b' ' * len(remainder):
        raise ValueError('Invalid trailing bytes, truncation, or unsupported extra member')
    return values, fields, {k: dict(v) for k, v in tags.items()}
