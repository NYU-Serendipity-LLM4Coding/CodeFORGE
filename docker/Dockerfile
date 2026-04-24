FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip build-essential git curl ca-certificates \
    python3-pandas python3-numpy python3-matplotlib python3-seaborn \
    gfortran gnucobol gnat \
    swi-prolog \
    octave \
    lua5.4 \
    tcl \
    regina-rexx \
    sbcl \
    ocaml \
    ldc \
    && rm -rf /var/lib/apt/lists/*

# Install Julia from the official binary distribution.
RUN curl -L "https://julialang-s3.julialang.org/bin/linux/x64/1.12/julia-1.12.2-linux-x86_64.tar.gz" -o /tmp/julia.tar.gz \
    && mkdir -p /opt \
    && tar -xzf /tmp/julia.tar.gz -C /opt \
    && rm /tmp/julia.tar.gz \
    && ln -s /opt/julia-1.12.2/bin/julia /usr/local/bin/julia

WORKDIR /work
