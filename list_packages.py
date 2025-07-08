# list_packages.py

from importlib.metadata import distributions

# with open('requirements.txt', 'w') as f:
with open('requirements_HARSAC.txt', 'w') as f:
    for dist in distributions():
        # dist.metadata["Name"] is the canonical project name,
        # fallback to dist.name if it’s missing
        name = dist.metadata.get('Name', dist.name)
        f.write(f"{name}=={dist.version}\n")
