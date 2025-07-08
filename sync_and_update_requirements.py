import subprocess
import sys
from packaging.requirements import Requirement
from packaging.version import parse as parse_version

RECEIVER_REQUIREMENTS_PATH = r'requirements_HARSAC.txt'
DONOR_REQUIREMENTS_PATH = r'requirements.txt'
MAX_RETRIES = 3
INSTALL_TIMEOUT = 600  # seconds per install (set None to disable)

def load_requirements(file_path):
    reqs = {}
    with open(file_path, 'r') as f:
        for line in f:
            text = line.strip()
            if not text or text.startswith('#'):
                continue
            try:
                requirement = Requirement(text)
            except Exception:
                continue  # skip bad lines
            name = requirement.name.lower()
            version = None
            if requirement.specifier:
                specs = list(requirement.specifier)
                if specs:
                    version = specs[0].version
            url = getattr(requirement, 'url', None)
            reqs[name] = {'requirement': requirement, 'version': version, 'url': url, 'raw': text}
    return reqs

def install_package(spec):
    for attempt in range(1, MAX_RETRIES + 1):
        print(f"Installing: {spec} (attempt {attempt})")
        try:
            subprocess.run([sys.executable, '-m', 'pip', 'install', spec, '-v'], timeout=INSTALL_TIMEOUT, check=True)
            print(f"    ✔ Success: {spec}")
            return True
        except subprocess.TimeoutExpired:
            print(f"    ✖ Timeout installing {spec} (attempt {attempt})")
        except subprocess.CalledProcessError as e:
            print(f"    ✖ Failed to install {spec}: {e} (attempt {attempt})")
        if attempt == MAX_RETRIES:
            print(f"    ✖ Giving up on {spec} after {MAX_RETRIES} attempts.")
    return False

def sync_requirements():
    receiver = load_requirements(RECEIVER_REQUIREMENTS_PATH)
    donor = load_requirements(DONOR_REQUIREMENTS_PATH)
    donor_modified = False

    # Install (sequentially)
    for pkg_name, pkg_info in donor.items():
        donor_req = pkg_info['requirement']
        donor_version = pkg_info['version']
        donor_url = pkg_info['url']

        if pkg_name in receiver:
            rec_info = receiver[pkg_name]
            rec_version = rec_info['version']
            rec_url = rec_info['url']

            if donor_url or rec_url:
                if donor_url != rec_url:
                    spec = f"{donor_req.name} @ {donor_url}" if donor_url else f"{donor_req.name}{donor_req.specifier}"
                    install_package(spec)
            else:
                if donor_version and rec_version and parse_version(donor_version) > parse_version(rec_version):
                    install_package(f"{donor_req.name}{donor_req.specifier}")
        else:
            if donor_url:
                install_package(f"{donor_req.name} @ {donor_url}")
            else:
                install_package(f"{donor_req.name}{donor_req.specifier}")

    # Update donor (in memory)
    for pkg_name, pkg_info in receiver.items():
        rec_req = pkg_info['requirement']
        rec_version = pkg_info['version']
        rec_url = pkg_info['url']
        update_needed = False

        if pkg_name in donor:
            donor_info = donor[pkg_name]
            donor_version = donor_info['version']
            donor_url = donor_info['url']

            if rec_url or donor_url:
                if rec_url != donor_url:
                    donor[pkg_name]['requirement'] = rec_req
                    donor[pkg_name]['version'] = rec_version
                    donor[pkg_name]['url'] = rec_url
                    donor[pkg_name]['raw'] = f"{rec_req.name} @ {rec_url}" if rec_url else f"{rec_req.name}{rec_req.specifier}"
                    donor_modified = True
            else:
                if rec_version and donor_version and parse_version(rec_version) > parse_version(donor_version):
                    donor[pkg_name]['requirement'] = rec_req
                    donor[pkg_name]['version'] = rec_version
                    donor[pkg_name]['url'] = rec_url
                    donor[pkg_name]['raw'] = f"{rec_req.name}{rec_req.specifier}"
                    donor_modified = True
        else:
            if rec_url:
                donor[pkg_name] = {'requirement': rec_req, 'version': rec_version, 'url': rec_url, 'raw': f"{rec_req.name} @ {rec_url}"}
            else:
                donor[pkg_name] = {'requirement': rec_req, 'version': rec_version, 'url': rec_url, 'raw': f"{rec_req.name}{rec_req.specifier}"}
            donor_modified = True

    # Write donor file ONCE at the end
    if donor_modified:
        with open(DONOR_REQUIREMENTS_PATH, 'w') as f:
            for info in donor.values():
                f.write(f"{info['raw']}\n")
        print(f"Updated donor requirements: {DONOR_REQUIREMENTS_PATH}")

if __name__ == '__main__':
    sync_requirements()
