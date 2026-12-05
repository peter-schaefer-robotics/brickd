{
  description = "CPU-first SO-101 robotics and computer vision lab";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      studioUv = pkgs.stdenvNoCC.mkDerivation {
        pname = "studio-uv";
        version = "0.13.7";
        src = pkgs.fetchurl {
          url = "https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-musl.tar.gz";
          sha256 = "287491da03f2a785c70fa75b13e1f849918c2f2b5415fe84876b8214eeb792f9";
        };
        dontBuild = true;
        installPhase = ''
          install -Dm755 uv "$out/bin/uv"
        '';
      };
      rerunView = pkgs.writeShellScriptBin "rerun-view" ''
        set -e
        viewer=$(uv run --locked python -c 'from pathlib import Path; import rerun_cli; print(Path(next(iter(rerun_cli.__path__))) / "rerun")')
        unset EGL_PLATFORM
        exec ${pkgs.glibc}/lib/ld-linux-x86-64.so.2 "$viewer" "$@"
      '';
      colab = pkgs.writeShellApplication {
        name = "colab";
        runtimeInputs = [ pkgs.uv pkgs.python312 pkgs.openssh ];
        text = ''
          unset PYTHONPATH PYTHONHOME
          export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          exec uv --no-config tool run --no-python-downloads \
            --python ${pkgs.python312}/bin/python3.12 --from google-colab-cli==0.8.0 colab "$@"
        '';
      };
      wheelLibraries = with pkgs; [
        stdenv.cc.cc.lib
        zlib
        glib
        libidn2
        libGL
        glfw
        vulkan-loader
        libx11
        libxext
        libxrandr
        libxcursor
        libxi
        libxinerama
        libxkbcommon
        libusb1
        libjpeg_turbo
        zstd
        wayland
        udev
      ];
      mkDevShell = { python, ffmpeg, uv, extraPackages } : pkgs.mkShell {
        packages = [ python uv ffmpeg pkgs.git pkgs.curl pkgs.openssh colab ] ++ extraPackages;
        UV_PYTHON = "${python}/bin/python3";
        UV_PYTHON_DOWNLOADS = "never";
        UV_NO_MANAGED_PYTHON = "1";
        shellHook = ''
          export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath (wheelLibraries ++ [ ffmpeg.lib ])}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          # evdev looks for input headers directly when generating its bindings.
          export C_INCLUDE_PATH="${pkgs.linuxHeaders}/include''${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
          export MUJOCO_GL="''${MUJOCO_GL:-egl}"
          export EGL_PLATFORM="''${EGL_PLATFORM:-surfaceless}"
          export __EGL_VENDOR_LIBRARY_FILENAMES="''${__EGL_VENDOR_LIBRARY_FILENAMES:-${pkgs.mesa}/share/glvnd/egl_vendor.d/50_mesa.json}"
          # Hardware GL by default (AMD radeonsi via the system driver); set SO101_SOFTWARE_GL=1 for llvmpipe.
          if [ -n "''${SO101_SOFTWARE_GL:-}" ]; then export LIBGL_ALWAYS_SOFTWARE=1; else unset LIBGL_ALWAYS_SOFTWARE; fi
          [ -d /run/opengl-driver/lib ] && export LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH"
          # ROCm PyTorch (.venv-rocm) on the Radeon 860M (gfx1152) needs the gfx1151 kernels.
          export HSA_OVERRIDE_GFX_VERSION="''${HSA_OVERRIDE_GFX_VERSION:-11.5.1}"
          export PYNPUT_BACKEND="''${PYNPUT_BACKEND:-dummy}"
        '';
      };
    in {
      devShells.${system} = {
        default = mkDevShell {
          python = pkgs.python312;
          ffmpeg = pkgs.ffmpeg_7;
          uv = pkgs.uv;
          extraPackages = [ rerunView ];
        };
        studio = mkDevShell {
          python = pkgs.python313;
          ffmpeg = pkgs.ffmpeg_8;
          uv = studioUv;
          extraPackages = [ pkgs.nodejs_24 ];
        };
      };
    };
}
