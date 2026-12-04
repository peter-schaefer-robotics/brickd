{
  description = "CPU-first SO-101 robotics and computer vision lab";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      python = pkgs.python312;
      ffmpeg = pkgs.ffmpeg_7;
      rerunView = pkgs.writeShellScriptBin "rerun-view" ''
        set -e
        viewer=$(uv run --locked python -c 'from pathlib import Path; import rerun_cli; print(Path(next(iter(rerun_cli.__path__))) / "rerun")')
        unset EGL_PLATFORM
        exec ${pkgs.glibc}/lib/ld-linux-x86-64.so.2 "$viewer" "$@"
      '';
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
        wayland
        udev
        ffmpeg.lib
      ];
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [ python pkgs.uv ffmpeg pkgs.git pkgs.curl rerunView ];
        UV_PYTHON = "${python}/bin/python3.12";
        UV_PYTHON_DOWNLOADS = "never";
        UV_NO_MANAGED_PYTHON = "1";
        shellHook = ''
          export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath wheelLibraries}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          # evdev looks for input headers directly when generating its bindings.
          export C_INCLUDE_PATH="${pkgs.linuxHeaders}/include''${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
          export MUJOCO_GL="''${MUJOCO_GL:-egl}"
          export EGL_PLATFORM="''${EGL_PLATFORM:-surfaceless}"
          export __EGL_VENDOR_LIBRARY_FILENAMES="''${__EGL_VENDOR_LIBRARY_FILENAMES:-${pkgs.mesa}/share/glvnd/egl_vendor.d/50_mesa.json}"
          export LIBGL_ALWAYS_SOFTWARE="''${LIBGL_ALWAYS_SOFTWARE:-1}"
          export PYNPUT_BACKEND="''${PYNPUT_BACKEND:-dummy}"
        '';
      };
    };
}
