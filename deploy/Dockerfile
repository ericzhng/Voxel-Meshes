# One container of the voxel mesh app, as ShinyProxy starts it for each signed-in person.
# Build from the repository root, on the server that will run it (the kernels are compiled for
# its processor):
#   docker build -f deploy/Dockerfile -t voxelmesh:latest .
FROM condaforge/miniforge3:latest

# A virtual display and OpenGL for VTK; libGLU for gmsh.
RUN apt-get update \
    && apt-get install -y --no-install-recommends xvfb xauth libgl1 libglu1-mesa \
    && rm -rf /var/lib/apt/lists/*

RUN conda install -y -n base python=3.12 numpy scipy h5py gmsh python-gmsh numba meshio pyyaml \
        pyvista vtk trame trame-vtk trame-vuetify \
    && conda clean -afy

COPY pyproject.toml README.md /opt/app/
COPY src /opt/app/src
RUN /opt/conda/bin/python -m pip install --no-deps /opt/app

# Compile the kernels once, into a cache that travels with the image.
ENV NUMBA_CACHE_DIR=/opt/numba-cache
COPY deploy/warm_up.py /opt/app/warm_up.py
RUN /opt/conda/bin/python /opt/app/warm_up.py

# The app runs as uid 1000, which the Ubuntu base image has already given to a user of its own.
RUN (userdel --remove ubuntu 2>/dev/null || true) \
    && useradd --uid 1000 --create-home app \
    && mkdir -p /data/projects \
    && chown -R app:app /data /opt/numba-cache
USER app
WORKDIR /home/app

ENV VOXELMESH_HOSTED=1 \
    VOXELMESH_PROJECTS=/data/projects \
    VOXELMESH_TIME_LIMIT=900
EXPOSE 8080
# --timeout 0: ShinyProxy decides when a container stops. The base image starts the command
# under tini, which xvfb-run needs: it hangs as the first process of a container.
CMD ["xvfb-run", "-a", "/opt/conda/bin/python", "-m", "voxelmesh_web", \
     "--server", "--host", "0.0.0.0", "--port", "8080", "--timeout", "0"]
