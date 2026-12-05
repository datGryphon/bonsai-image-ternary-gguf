{ pkgs ? import <nixpkgs> {} }:

let
  sdCpp = builtins.fetchGit {
    url = "https://github.com/leejet/stable-diffusion.cpp.git";
    rev = "5fdf590e4aa44598bdaeec3fbfa956aaed98b609";
    ref = "master";
  };

  llamaCpp = builtins.fetchGit {
    url = "https://github.com/ggml-org/llama.cpp.git";
    rev = "59b716523f1ba73be12a9f0f51eb4c072b7fa523";
    ref = "master";
  };
in
(pkgs.mkShell.override { stdenv = pkgs.llvmPackages.stdenv; }) {
  packages = with pkgs; [
    cmake
    ninja
    pkg-config
    llvmPackages.openmp
    vulkan-headers
    vulkan-loader
    vulkan-tools
    shaderc
    spirv-headers
    git
    curl
    python312
    uv
  ];

  NIX_ENFORCE_PURITY = "0";
  UV_PYTHON_DOWNLOADS = "never";
  UV_PYTHON_PREFERENCE = "only-system";
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib ];

  shellHook = ''
    cmake -S ${sdCpp} -B .runtime -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSD_USE_UPSTREAM_GGML=ON \
      -DSD_GGML_SOURCE_DIR=${llamaCpp}/ggml \
      -DSD_WEBP=OFF \
      -DSD_WEBM=OFF \
      -DSD_SERVER_BUILD_FRONTEND=OFF \
      -DSD_OPENSSL=OFF \
      -DSD_VULKAN=ON \
      -DGGML_NATIVE=ON \
      -DGGML_OPENMP=ON || exit 1

    cmake --build .runtime --target sd-cli -j4 || exit 1
    export PATH="$PWD/.runtime/bin:$PATH"
  '';
}
