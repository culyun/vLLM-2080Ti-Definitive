{
  description = ''
    Sandboxed uv venv for the Muse Glimmer 1.5 TP2 trial on the two 2080 Ti (SM75).
    Nix supplies python 3.12, uv, gcc libs and a curated host-driver lib dir;
    uv installs the pinned upstream vLLM nightly wheel (dev217, commit 124544149d)
    and its torch 2.14 cu130 stack into a venv OUTSIDE the repo. Nothing is
    installed on the host. Fork patches are applied to the venv's site-packages
    by tools/muse/apply_patches.sh, never to the host.
  '';
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
      pkgsB = import nixpkgs { inherit system; config.allowUnfree = true; config.cudaCapabilities = [ "7.5" ]; };
      cudaB = pkgsB.cudaPackages_13_0;
      gccB = pkgsB.gcc15;
      # CUDA 13.0 toolkit + glibc-2.41 rsqrt header fix (copied from the alan reference flake).
      cudaHome = pkgsB.runCommand "cuda-13.0-sm75-home" { } ''
        cp -rP ${cudaB.cudatoolkit}/. $out/
        chmod -R u+w $out

        crt=$out/include/crt
        for f in math_functions.h math_functions.hpp; do
          cp --remove-destination "$(readlink -f "$crt/$f")" "$crt/$f"
          chmod u+w "$crt/$f"
        done

        substituteInPlace $crt/math_functions.h \
          --replace-fail \
            '#  if __GNUC_PREREQ(2,41) && (__GLIBC_USE_ISOC23' \
            '#  if __GLIBC_PREREQ(2,41) && (__GLIBC_USE_ISOC23' \
          --replace-fail \
            'rsqrt(double x) noexcept (true);' \
            'rsqrt(double x) _NV_RSQRT_SPECIFIER;' \
          --replace-fail \
            'rsqrtf(float x) noexcept (true);' \
            'rsqrtf(float x) _NV_RSQRT_SPECIFIER;' \
          --replace-fail \
            '__func__(double rsqrt(double a));' \
            '__func__(double rsqrt(double a) _NV_RSQRT_SPECIFIER);' \
          --replace-fail \
            '__func__(float rsqrtf(float a));' \
            '__func__(float rsqrtf(float a) _NV_RSQRT_SPECIFIER);'

        # Define _NV_RSQRT_SPECIFIER right after the glibc feature block
        # (the first `#endif` following the __GLIBC_PREREQ(2,41) line).
        awk '
          /__GLIBC_PREREQ\(2,41\)/ { seen = 1 }
          { print }
          seen == 1 && /^#endif/ {
            print "#if defined(__GNUC__) && !defined(__ANDROID__) && !defined(__QNX__) && !defined(__APPLE__) && !defined(__HORIZON__) && __GLIBC_PREREQ(2,42)"
            print "#  define _NV_RSQRT_SPECIFIER noexcept(true)"
            print "#else"
            print "#  define _NV_RSQRT_SPECIFIER"
            print "#endif"
            seen = 2
          }
        ' $crt/math_functions.h > math_functions.h.new
        grep -q '_NV_RSQRT_SPECIFIER noexcept' math_functions.h.new
        mv math_functions.h.new $crt/math_functions.h

        substituteInPlace $crt/math_functions.hpp \
          --replace-fail \
            '__func__(double rsqrt(const double a) throw())' \
            '__func__(double rsqrt(const double a)) _NV_RSQRT_SPECIFIER' \
          --replace-fail \
            '__func__(float rsqrtf(const float a) throw())' \
            '__func__(float rsqrtf(const float a) _NV_RSQRT_SPECIFIER)'

        mkdir -p $out/targets/x86_64-linux
        ln -s ../../include $out/targets/x86_64-linux/include
        ln -s ../../lib $out/targets/x86_64-linux/lib

        # nvcc locates nvcc.profile (and so TOP/INCLUDES) from its *real*
        # path, i.e. the cuda_nvcc store path, whose include/ has no CUDA
        # headers. Copy the binary in and point the profile's include root
        # at $(TOP)/include (the patched tree above), so plain `nvcc x.cu`
        # works without setup-hook -I flags and can only see patched crt.
        nvcc_real=$(readlink -f $out/bin/nvcc)
        rm $out/bin/nvcc $out/bin/nvcc.profile
        cp $nvcc_real $out/bin/nvcc
        sed -E 's|"-I/nix/store/[^"/]*cuda_nvcc[^"/]*/include"|"-I$(TOP)/include"|' \
          "$(dirname $nvcc_real)/nvcc.profile" > $out/bin/nvcc.profile
        grep -qF '"-I$(TOP)/include"' $out/bin/nvcc.profile
      '';
      libPath = pkgs.lib.makeLibraryPath [ pkgs.gcc15.cc.lib pkgs.zlib pkgs.openssl ];
      shellHook = ''
        export MUSE_ROOT="''${MUSE_ROOT:-$HOME/ai/muse-tp2}"
        export UV_PROJECT_ENVIRONMENT="$MUSE_ROOT/.venv"
        export UV_CACHE_DIR="$MUSE_ROOT/uv-cache"
        export UV_PYTHON_DOWNLOADS=never
        export HF_HOME="''${HF_HOME:-$MUSE_ROOT/hf}"
        export VLLM_CACHE_ROOT="$MUSE_ROOT/vllm-cache"
        export TORCH_CUDA_ARCH_LIST=7.5
        # Only the NVIDIA driver userspace libs from the host (never all of /usr/lib).
        d="$MUSE_ROOT/driver-libs"; mkdir -p "$d"; rm -f "$d"/*
        for f in /usr/lib/libcuda.so* /usr/lib/libnvidia-ml.so* /usr/lib/libnvidia-ptxjitcompiler.so* /usr/lib/libnvidia-nvvm.so* /usr/lib/libnvidia-cfg.so*; do
          [ -e "$f" ] && ln -sf "$f" "$d/"
        done
        export LD_LIBRARY_PATH="$d:${libPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      '';
    in {
      devShells.${system} = { build = pkgsB.mkShellNoCC {
        packages = [ pkgs.uv pkgs.patch pkgs.python312 gccB cudaB.nccl cudaB.nccl.dev pkgsB.cmake pkgsB.ninja pkgsB.git pkgsB.ccache pkgsB.pkg-config pkgsB.curl pkgsB.which pkgsB.numactl ];
        shellHook = shellHook + ''
          export MUSE_ROOT="''${MUSE_ROOT:-$HOME/ai/muse-tp2}"
          export CUDA_HOME=${cudaHome}
          export CUDAToolkit_ROOT=$CUDA_HOME
          export CC=${gccB}/bin/gcc CXX=${gccB}/bin/g++ CUDAHOSTCXX=${gccB}/bin/g++
          export TORCH_CUDA_ARCH_LIST=7.5 CMAKE_CUDA_ARCHITECTURES=75
          export NCCL_ROOT=${cudaB.nccl}
          export NCCL_INCLUDE_DIR=${cudaB.nccl.dev}/include NCCL_LIBRARY=${cudaB.nccl}/lib/libnccl.so
          export CCACHE_DIR="$MUSE_ROOT/ccache"
          # Host driver libs only (curated), after the toolkit; never all of /usr/lib.
          d="$MUSE_ROOT/driver-libs"; mkdir -p "$d"
          export LD_LIBRARY_PATH="$d:${cudaB.nccl}/lib:${pkgsB.lib.makeLibraryPath [ gccB.cc.lib ]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export LIBRARY_PATH="$d:$CUDA_HOME/lib:${cudaB.nccl}/lib''${LIBRARY_PATH:+:$LIBRARY_PATH}"
          export PATH="${gccB}/bin:$CUDA_HOME/bin:$PATH"
        '';
      };
      default = pkgs.mkShellNoCC {
        packages = [ pkgs.python312 pkgs.uv pkgs.patch pkgs.git pkgs.curl pkgs.gnumake ];
        inherit shellHook;
      }; };
    };
}
