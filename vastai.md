# Guide for vastai GPU setup 

1. Create your SSH key(skip if you have one)

```bash
ssh-keygen -t ed25519 -C "vast"
cat ~/.ssh/id_ed25519.pub     # copy this
```

2. Vast.ai account 
- Sign up, add $5 credit. 
- Go to Account -> SSH keys and paste the public key. Do this before renting or the instance won't accept your key. 


3. Prepare the repo and push to github 
```bash 
mkdir sglite && cd sglite
git init
uv init
mkdir notes src scripts
printf ".venv/\n__pycache__/\n" > .gitignore
```

Put these below scrips in the scripts directory so the remote setup is one command. 

`scripts/setup.sh`
```bash 
#!/usr/bin/env bash
set -e
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv venv --python 3.12
source .venv/bin/activate
uv pip install --prerelease=allow sglang
python -c "import sglang; print(sglang.__version__)"
```


`scripts/serve.sh`
```bash 
#!/usr/bin/env bash
source .venv/bin/activate
python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B \
  --host 127.0.0.1 --port 30000 --mem-fraction-static 0.6 --context-length 8192
```