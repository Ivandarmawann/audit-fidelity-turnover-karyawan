"""Locate the five saved seeds or extract their review ZIP before aggregation."""
from pathlib import Path, PurePosixPath
import importlib, json, stat, zipfile


def resolve_saved_results(preferred_root, seeds, *, search_dirs=None,
                          zip_path=None, upload_when_missing=True):
    seeds = tuple(int(seed) for seed in seeds)
    preferred_root = Path(preferred_root).expanduser()
    directories = [Path.cwd(), preferred_root.parent, preferred_root.parent.parent]
    if Path('/content').is_dir(): directories.append(Path('/content'))
    if search_dirs is not None: directories.extend(Path(p).expanduser() for p in search_dirs)
    directories = list(dict.fromkeys(p.resolve() for p in directories if p.is_dir()))

    def complete(root):
        return all((root/f'seed_{seed}'/'run_manifest.json').is_file() for seed in seeds)

    candidates = [preferred_root]
    for directory in directories:
        candidates.extend([directory/'per_seed', directory/'Paket_Replikasi_Attrition_5Seed'/'per_seed'])
        # Supports renamed extraction folders, without scanning whole Drive trees.
        for folder in directory.glob('*'):
            if folder.is_dir():
                candidates.extend([folder/'per_seed',folder/'Paket_Replikasi_Attrition_5Seed'/'per_seed'])
    for root in dict.fromkeys(candidates):
        if complete(root):
            print('Hasil tersimpan ditemukan:', root)
            return root.resolve()

    def extract_package(path):
        path = Path(path).expanduser().resolve()
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            roots = set()
            for name in names:
                member = PurePosixPath(name)
                if member.name == 'run_manifest.json' and len(member.parts) >= 3:
                    root = member.parents[1]
                    if all(str(root/f'seed_{seed}'/'run_manifest.json') in names for seed in seeds):
                        roots.add(root)
            if len(roots) != 1:
                raise ValueError(f'{path.name} bukan satu paket hasil lengkap untuk seed {seeds}.')
            relative_root = roots.pop()
            # A fresh staging folder avoids replacing an incomplete user directory.
            import tempfile
            destination = Path(tempfile.mkdtemp(prefix='attrition_saved_',dir=Path.cwd()))
            for member in archive.infolist():
                rel = PurePosixPath(member.filename)
                mode = member.external_attr >> 16
                if rel.is_absolute() or '..' in rel.parts or '\\' in member.filename or stat.S_ISLNK(mode):
                    raise ValueError(f'Path ZIP tidak valid: {member.filename}')
                target = (destination/Path(*rel.parts)).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError(f'Path ZIP keluar dari direktori ekstraksi: {member.filename}')
            print('Mengekstrak paket:', path.name)
            archive.extractall(destination)
        root = destination/Path(*relative_root.parts)
        if not complete(root): raise FileNotFoundError('Ekstraksi belum menghasilkan kelima manifest seed.')
        print('Lima folder seed siap:', root)
        return root.resolve()

    if zip_path is not None: return extract_package(zip_path)
    archives = []
    for directory in directories:
        archives.extend(directory.glob('Paket_Replikasi_Attrition_5Seed*.zip'))
    for path in sorted(set(archives), key=lambda p:p.stat().st_mtime, reverse=True):
        try: return extract_package(path)
        except (zipfile.BadZipFile, ValueError) as error:
            # Report why a similarly named upload cannot be used.
            print(str(error))

    message = (
        'Folder hasil belum ditemukan. Unggah Paket_Replikasi_Attrition_5Seed.zip '
        'ke folder kerja lalu jalankan sel ini lagi, atau set SAVED_RESULTS_ROOT '
        'ke folder per_seed hasil ekstraksi. USE_SAVED_RESULTS=False hanya untuk '
        'menghitung ulang seluruh eksperimen, bukan memperbaiki lokasi file.'
    )
    if upload_when_missing:
        try: files = importlib.import_module('google.colab.files')
        except ImportError: raise FileNotFoundError(message) from None
        print('Pilih Paket_Replikasi_Attrition_5Seed.zip pada dialog upload Colab.')
        uploaded = files.upload()
        uploaded_paths = [Path(name) for name in uploaded if name.lower().endswith('.zip')]
        del uploaded
        if len(uploaded_paths) != 1:
            raise FileNotFoundError('Pilih tepat satu ZIP paket hasil, lalu jalankan sel ini lagi.')
        return extract_package(uploaded_paths[0])
    raise FileNotFoundError(message)
