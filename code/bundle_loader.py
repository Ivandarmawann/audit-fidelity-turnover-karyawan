from pathlib import Path,PurePosixPath
import tempfile,zipfile,stat,importlib

def resolve_audit_bundle(preferred_root,seeds,*,require_controls=True,zip_path=None,allow_upload=True):
    seeds=tuple(int(s) for s in seeds);preferred_root=Path(preferred_root).expanduser()
    directories=[Path.cwd(),preferred_root.parent,preferred_root.parent.parent]
    if Path('/content').is_dir():directories.append(Path('/content'))
    directories=list(dict.fromkeys(p.resolve() for p in directories if p.is_dir()))
    def complete(root):
        base=all((root/f'seed_{s}'/'run_manifest.json').is_file() for s in seeds)
        control=all((root.parent/'lime_control'/f'seed_{s}'/'summary/coverage.json').is_file() for s in seeds)
        return base and (control or not require_controls)
    def extract(path):
        path=Path(path).expanduser().resolve()
        with zipfile.ZipFile(path) as archive:
            names=set(archive.namelist());roots=set()
            for name in names:
                member=PurePosixPath(name)
                if member.name!='run_manifest.json' or len(member.parts)<3:continue
                root=member.parents[1]
                base=all(str(root/f'seed_{s}'/'run_manifest.json') in names for s in seeds)
                control=all(str(root.parent/'lime_control'/f'seed_{s}'/'summary/coverage.json') in names for s in seeds)
                if base and (control or not require_controls):roots.add(root)
            if len(roots)!=1:
                raise ValueError(f'{path.name} belum berisi paket lengkap yang diperlukan. Pilih ZIP terbaru dengan hasil kontrol LIME lima seed.')
            root=roots.pop();destination=Path(tempfile.mkdtemp(prefix='attrition_audit_',dir=Path.cwd()))
            for member in archive.infolist():
                rel=PurePosixPath(member.filename)
                if rel.is_absolute() or '..' in rel.parts or '\\' in member.filename or stat.S_ISLNK(member.external_attr>>16):
                    raise ValueError('Path ZIP tidak valid: '+member.filename)
                if not (destination/Path(*rel.parts)).resolve().is_relative_to(destination.resolve()):
                    raise ValueError('Path ZIP di luar folder ekstraksi: '+member.filename)
            print('Mengekstrak paket:',path.name);archive.extractall(destination)
        found=destination/Path(*root.parts)
        if not complete(found):raise FileNotFoundError('Paket belum lengkap setelah ekstraksi.')
        return found.resolve()
    if zip_path is not None:return extract(zip_path)
    candidates=[preferred_root]
    for directory in directories:
        candidates.extend([directory/'per_seed',directory/'Paket_Replikasi_Attrition_5Seed'/'per_seed'])
        for folder in directory.glob('*'):
            if folder.is_dir():candidates.extend([folder/'per_seed',folder/'Paket_Replikasi_Attrition_5Seed'/'per_seed'])
    for root in dict.fromkeys(candidates):
        if complete(root):print('Paket lengkap ditemukan:',root);return root.resolve()
    archives={p for directory in directories for p in directory.glob('Paket_Replikasi_Attrition_5Seed*.zip')}
    for path in sorted(archives,key=lambda p:p.stat().st_mtime,reverse=True):
        try:return extract(path)
        except (ValueError,zipfile.BadZipFile) as error:print(str(error))
    if allow_upload:
        try:files=importlib.import_module('google.colab.files')
        except ImportError:pass
        else:
            print('Pilih ZIP terbaru Paket_Replikasi_Attrition_5Seed.zip. File IPYNB saja tidak memuat hasil eksperimen.')
            uploaded=files.upload();paths=[Path(n) for n in uploaded if n.lower().endswith('.zip')];del uploaded
            if len(paths)!=1:raise FileNotFoundError('Pilih tepat satu ZIP, lalu jalankan ulang sel ini.')
            return extract(paths[0])
    raise FileNotFoundError('Unggah ZIP paket terbaru atau isi SAVED_RESULTS_ROOT dengan lokasi folder per_seed yang lengkap. Mode baca tidak otomatis melatih ulang model.')
