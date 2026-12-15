# essentia-tagger: MAEST/Discogs-519 classifier service + tag index pipeline.
#
# One flake, role-named programs (server / sync / build / serve / extract).
# The flake provides packages only; deployment is external to this flake.
#
# Models are fetched from essentia.upf.edu into the nix store (never vendored):
#   ESSENTIA_EMBEDDING_MODEL   discogs-maest-30s-pw-519l-2.pb     (MAEST embeddings)
#   ESSENTIA_CLASSIFIER_HEAD   genre_discogs519-...-519l-1.pb     (519-style head)
#   ESSENTIA_CLASSES_JSON      genre_discogs519-...-519l-1.json   (class names; builder needs this too)
#
# Two venv flavors, both built once from exactly-pinned requirement files:
#   full (requirements.txt): essentia-tensorflow + tensorflow[and-cuda] + CUDA
#     wheels (~3.5GB) — server + extract (the GPU side) only.
#   lite (requirements-lite.txt): numpy only — sync + build + serve (the index
#     side never touches a model, it just moves/stores/derives JSON).
#
# essentia packaging reality (why the venv exists at all): nixpkgs has no
# essentia(-tensorflow) and its python tensorflow was removed long ago;
# essentia's prebuilt wheels are cp310-only. => pinned nixos-25.05 python310.
# essentia-tensorflow bundles a monolithic TF 2.5 whose CUDA 11 sonames come
# from the pinned nvidia-*-cu11 wheels; driver libcuda comes from
# /run/opengl-driver. Delete the venv dir to force a rebuild.
{
  description = "essentia-tagger: MAEST/Discogs-519 classifier + tag index";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.05";

  outputs = { self, nixpkgs }:
    let
      lib = nixpkgs.lib;
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      python = pkgs.python310;

      essentia-models = pkgs.runCommand "essentia-models"
        {
          embPb = pkgs.fetchurl {
            url = "https://essentia.upf.edu/models/feature-extractors/maest/discogs-maest-30s-pw-519l-2.pb";
            hash = "sha256-kng/6yEYdEPQWLTxbXp29HiI1D+9x6KOi8yOAkYDvSA=";
          };
          embJson = pkgs.fetchurl {
            url = "https://essentia.upf.edu/models/feature-extractors/maest/discogs-maest-30s-pw-519l-2.json";
            hash = "sha256-gyQKpVP/tJGw7FokVl62ElU+XzjaUgdAPCW4kMWzSs0=";
          };
          headPb = pkgs.fetchurl {
            url = "https://essentia.upf.edu/models/classification-heads/genre_discogs519/genre_discogs519-discogs-maest-30s-pw-519l-1.pb";
            hash = "sha256-D11h2bYuSifawFiSbphutCTcoP25IMBmq1MVginP9Jg=";
          };
          headJson = pkgs.fetchurl {
            url = "https://essentia.upf.edu/models/classification-heads/genre_discogs519/genre_discogs519-discogs-maest-30s-pw-519l-1.json";
            hash = "sha256-BwFaifGg6bfNzrY5M3gwI9hfOsSzbOXBtUiL0futIwQ=";
          };
        } ''
        mkdir -p $out
        ln -s $embPb   $out/discogs-maest-30s-pw-519l-2.pb
        ln -s $embJson $out/discogs-maest-30s-pw-519l-2.json
        ln -s $headPb  $out/genre_discogs519-discogs-maest-30s-pw-519l-1.pb
        ln -s $headJson $out/genre_discogs519-discogs-maest-30s-pw-519l-1.json
      '';

      modelEnvAttrs = {
        ESSENTIA_EMBEDDING_MODEL = "${essentia-models}/discogs-maest-30s-pw-519l-2.pb";
        ESSENTIA_CLASSIFIER_HEAD = "${essentia-models}/genre_discogs519-discogs-maest-30s-pw-519l-1.pb";
        ESSENTIA_CLASSES_JSON = "${essentia-models}/genre_discogs519-discogs-maest-30s-pw-519l-1.json";
      };

      # Shared venv bootstrap: dev shell and service wrappers use the same logic.
      # Venv location: $TAGGER_VENV, defaulting to $PWD/.venv (dev); systemd units
      # set TAGGER_VENV to their StateDirectory. `lite` = numpy-only venv for the
      # index side (no models ever load there).
      ensureVenv = lite:
        let
          req = if lite then ./requirements-lite.txt else ./requirements.txt;
          probe = if lite then "import numpy" else "import numpy, essentia.standard";
          nvidiaGlob = lib.optionalString (!lite) ''
            _nv() {
              _n=""
              for _d in "$VIRTUAL_ENV"/lib/python3.10/site-packages/nvidia/*/lib; do
                [ -d "$_d" ] && _n="$_n$_d:"
              done
              export LD_LIBRARY_PATH="''${_n}/run/opengl-driver/lib:$LD_LIBRARY_PATH"
            }
            _nv
          '';
        in ''
          export VIRTUAL_ENV="''${TAGGER_VENV:-$PWD/.venv}"
          export TF_CPP_MIN_LOG_LEVEL=3
          export SSL_CERT_FILE="${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
          export PATH="${pkgs.zstd}/bin:${pkgs.ffmpeg}/bin:$PATH"
          # pip wheels dlopen libz/libstdc++ — needed by the import probes below
          # too, so this goes BEFORE any venv check (numpy fails on libz otherwise)
          export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:${pkgs.zlib}/lib:${pkgs.zstd}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          ${nvidiaGlob}
          _req_hash='${req}'   # store path doubles as a content hash
          _need=0
          { [ ! -x "$VIRTUAL_ENV/bin/python" ] || [ ! -f "$VIRTUAL_ENV/.installed" ] \
            || [ ! -f "$VIRTUAL_ENV/.req-hash" ] \
            || [ "$(cat "$VIRTUAL_ENV/.req-hash" 2>/dev/null)" != "$_req_hash" ]; } && _need=1
          if [ "$_need" = 1 ]; then
            # serialize concurrent bootstraps (dev shells / parallel services)
            exec 9>"$VIRTUAL_ENV.lock"
            flock -w 1800 9 || true
            { [ -x "$VIRTUAL_ENV/bin/python" ] && [ -f "$VIRTUAL_ENV/.installed" ] \
              && [ -f "$VIRTUAL_ENV/.req-hash" ] \
              && [ "$(cat "$VIRTUAL_ENV/.req-hash" 2>/dev/null)" = "$_req_hash" ]; } && _need=0
            if [ "$_need" = 1 ]; then
              # adopt a legacy (pre-hash-marker) venv only if it actually imports
              if [ -f "$VIRTUAL_ENV/.installed" ] && [ ! -f "$VIRTUAL_ENV/.req-hash" ] \
                 && "$VIRTUAL_ENV/bin/python" -c '${probe}' >/dev/null 2>&1; then
                echo "essentia-tagger: adopting existing venv"
                printf '%s' "$_req_hash" > "$VIRTUAL_ENV/.req-hash"
              else
                echo "essentia-tagger: creating venv + installing pinned requirements..."
                rm -rf "$VIRTUAL_ENV"
                ${python}/bin/python -m venv "$VIRTUAL_ENV"
                "$VIRTUAL_ENV/bin/python" -m pip install --disable-pip-version-check --upgrade pip
                "$VIRTUAL_ENV/bin/python" -m pip install --disable-pip-version-check -r '${req}'
                ${lib.optionalString (!lite) "_nv"}
                # hard verify: the import MUST succeed before the venv is trusted
                # (a sentinel over a broken venv caused the PASSENGER crash loop)
                if ! "$VIRTUAL_ENV/bin/python" -c '${probe}'; then
                  echo "essentia-tagger: FATAL: venv installed but import probe failed" >&2
                  exit 1
                fi
                touch "$VIRTUAL_ENV/.installed"
                printf '%s' "$_req_hash" > "$VIRTUAL_ENV/.req-hash"
              fi
            fi
            exec 9>&-
          fi
          export PATH="$VIRTUAL_ENV/bin:$PATH"
          ${lib.optionalString (!lite) "_nv"}
          # pip wheels dlopen libz/libstdc++: needed on both lite and full
          export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:${pkgs.zlib}/lib:${pkgs.zstd}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          ${lib.optionalString (!lite) ''
            # NVIDIA driver shim + CUDA libs from the pip wheels (GPU side only)
            _nvidia_libs=""
            for _d in "$VIRTUAL_ENV"/lib/python3.10/site-packages/nvidia/*/lib; do
              [ -d "$_d" ] && _nvidia_libs="$_nvidia_libs$_d:"
            done
            export LD_LIBRARY_PATH="''${_nvidia_libs}/run/opengl-driver/lib:$LD_LIBRARY_PATH"
            unset _nvidia_libs _d
          ''}
        '';

      # Role-named app wrapper: ensure env, then exec the program.
      # lite = index-side tools (sync/build/serve); everything else is GPU-side.
      mkWrapper = name: module: lite:
        pkgs.writeShellScriptBin name ''
          set -euo pipefail
          ${ensureVenv lite}
          ${lib.concatStringsSep "\n"
            (lib.mapAttrsToList (k: v: "export ${k}='${v}'") modelEnvAttrs)}
          exec python "${./src}/${module}" "$@"
        '';
      appOf = name: drv: { type = "app"; program = "${drv}/bin/${name}"; };
      wrappers = {
        tagger-server = mkWrapper "tagger-server" "server.py" false;
        tagger-extract = mkWrapper "tagger-extract" "extract.py" false;
        tagger-sync = mkWrapper "tagger-sync" "sync.py" true;
        tagger-build = mkWrapper "tagger-build" "build.py" true;
        tagger-atlas = mkWrapper "tagger-atlas" "atlas.py" true;
        tagger-serve = mkWrapper "tagger-serve" "serve.py" true;
        tagger-radiomap = mkWrapper "tagger-radiomap" "radiomap.py" true;
      };
    in
    {
      packages.${system} = wrappers // { inherit essentia-models; };
      apps.${system} = builtins.mapAttrs appOf wrappers;

      devShells.${system}.default = pkgs.mkShell {
        packages = [ python pkgs.jq pkgs.ffmpeg pkgs.zstd essentia-models ];
        shellHook = ''
          ${ensureVenv false}
          ${lib.concatStringsSep "\n"
            (lib.mapAttrsToList (k: v: "export ${k}='${v}'") modelEnvAttrs)}
          echo "essentia-tagger dev shell (venv: $VIRTUAL_ENV)"
        '';
      };
    };
}
