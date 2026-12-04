"""FloPyArcade CLI: fetch simulator binaries and surrogate data.

Usage:
    flopyarcade fetch-simulators [--platform auto|linux|mac|win32|win64]
    flopyarcade fetch-data
"""

import argparse
import platform
import sys
from os import environ, makedirs
from os.path import exists, join
from pathlib import Path
from shutil import copy2
from urllib.request import urlretrieve


def _detect_platform():
    """Detect current platform for simulator selection."""
    system = platform.system().lower()
    if system == 'linux':
        return 'linux'
    elif system == 'darwin':
        return 'mac'
    elif system == 'windows':
        arch = platform.architecture()[0]
        if '64' in arch:
            return 'win64'
        return 'win32'
    return 'linux'


def fetch_simulators(platform_arg='auto'):
    """Fetch simulator binaries via Git LFS or download from GitHub release."""
    if platform_arg == 'auto':
        platform_arg = _detect_platform()

    pkg_dir = Path(__file__).parent
    sim_dir = pkg_dir / 'simulators' / platform_arg

    if sim_dir.exists() and any(sim_dir.iterdir()):
        print(f'Simulators for {platform_arg} already present at {sim_dir}')
        return 0

    print(f'Fetching simulators for {platform_arg}...')

    # Try git lfs pull first (if in a git repo with LFS)
    import subprocess
    try:
        result = subprocess.run(
            ['git', 'lfs', 'pull', f'--include=flopyarcade/simulators/{platform_arg}/*'],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode == 0:
            if sim_dir.exists() and any(sim_dir.iterdir()):
                print(f'Simulators fetched via Git LFS: {sim_dir}')
                return 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Fallback: download from GitHub release
    release_url = (
        'https://github.com/philipphoehn/flopyarcade/releases/latest/download'
    )
    filenames = {
        'linux': ['mf2005', 'mf6', 'mp6', 'libmf6.so'],
        'mac': ['mf2005', 'mf6', 'mp6', 'libmf6.so'],
        'win32': ['mf2005.exe', 'mf6.exe', 'mp6.exe', 'libmf6.dll'],
        'win64': ['mf2005.exe', 'mf6.exe', 'mp6.exe', 'libmf6.dll'],
    }

    makedirs(str(sim_dir), exist_ok=True)
    for fname in filenames.get(platform_arg, []):
        dest = sim_dir / fname
        if dest.exists():
            continue
        url = f'{release_url}/sim_{platform_arg}_{fname}'
        print(f'  downloading {fname}...')
        try:
            urlretrieve(url, str(dest))
        except Exception as e:
            print(f'  WARNING: could not download {fname}: {e}')
            return 1

    print(f'Simulators ready at {sim_dir}')
    return 0


def fetch_data():
    """Fetch surrogate .npz lookup tables from GitHub release."""
    pkg_dir = Path(__file__).parent
    data_dir = pkg_dir / 'surrogates' / 'data'

    if data_dir.exists() and any(data_dir.glob('*.npz')):
        print(f'Surrogate data already present at {data_dir}')
        return 0

    print('Fetching surrogate data...')
    makedirs(str(data_dir), exist_ok=True)

    release_url = (
        'https://github.com/philipphoehn/flopyarcade/releases/latest/download'
    )
    # Download the archive and extract
    archive_path = data_dir / 'greens_tables.zip'
    url = f'{release_url}/surrogate_greens_tables.zip'
    print(f'  downloading {url} ...')
    try:
        urlretrieve(url, str(archive_path))
    except Exception as e:
        print(f'  WARNING: could not download surrogate data: {e}')
        print('  Install with: pip install flopyarcade[surrogates]')
        return 1

    import zipfile
    with zipfile.ZipFile(str(archive_path), 'r') as zf:
        zf.extractall(str(data_dir))
    archive_path.unlink(missing_ok=True)

    npz_count = len(list(data_dir.glob('*.npz')))
    print(f'Surrogate data ready: {npz_count} .npz files at {data_dir}')
    return 0


def _cli_main():
    parser = argparse.ArgumentParser(
        prog='flopyarcade',
        description='FloPyArcade: fetch binaries and data assets',
    )
    sub = parser.add_subparsers(dest='command')

    # fetch-simulators
    p_sim = sub.add_parser('fetch-simulators', help='Download simulator binaries')
    p_sim.add_argument(
        '--platform',
        choices=['auto', 'linux', 'mac', 'win32', 'win64'],
        default='auto',
        help='Target platform (default: auto-detect)',
    )

    # fetch-data
    sub.add_parser('fetch-data', help='Download surrogate .npz lookup tables')

    args = parser.parse_args()

    if args.command == 'fetch-simulators':
        sys.exit(fetch_simulators(args.platform))
    elif args.command == 'fetch-data':
        sys.exit(fetch_data())
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == '__main__':
    _cli_main()
