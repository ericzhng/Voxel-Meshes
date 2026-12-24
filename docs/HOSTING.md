# Hosting the app for invited people

How to run Voxel Meshes on a Linux server so that the people you invite can use it from a browser.

**Status:** the setup in [deploy/](../deploy/) has not been run on a server. CI builds the image,
checks OpenGL and the CAD library in it, and checks that it serves the page. CI also has steps,
not yet run, that start Caddy and ShinyProxy with two trial accounts and work through the list
below. Sign-in through your provider and the certificate for your domain can only be tried on your
server. Work through [Check after installing](#check-after-installing) before you invite anyone.

## How it works

```text
browser ──HTTPS──> Caddy ──> ShinyProxy ──> one container of the app for each signed-in person
```

- [Caddy](https://caddyserver.com/) gets the HTTPS certificate.
- [ShinyProxy](https://shinyproxy.io/) signs people in, starts a container when someone opens the
  app, and stops it when the tab is closed.
- Each container has its own memory and CPU limits and sees only its owner's project folder.

In a container the app runs in hosted mode (`VOXELMESH_HOSTED=1`). People upload models and
download meshes. "Save on this computer" and opening files by a typed path are off, and the server
refuses them too. Projects are saved in the person's folder on the server.

## What you need

- A Linux server with Docker Engine and its Compose plugin. About 8 cores and 32 GB serve four people
  who mesh large grids at once. In tests on a PC, a 512³ mesh peaked at 2 to 3 GB.
- A domain name that points to the server, with ports 80 and 443 open.
- An account with a sign-in provider that supports OpenID. The settings are written for Google.
- A decision on gmsh, which reads the CAD files. It is GPL, and [its site](https://gmsh.info/)
  asks for a commercial licence in closed-source software. Have this checked before you give the
  image or the code to anyone else.

## Install

All commands run on the server, in a copy of this repository.

1. Build the image. Build it on the server itself, because the compiled kernels are made for the
   processor that builds them.

   ```bash
   docker build -f deploy/Dockerfile -t voxelmesh:latest .
   ```

2. Register an OAuth client with your provider (Google: Cloud console, "Credentials", "OAuth client
   ID", type "Web application"). The redirect address is
   `https://<your domain>/login/oauth2/code/shinyproxy`.

3. Create the settings file and fill in the domain, the client ID and secret, and the group of the
   Docker socket. Never commit this file.

   ```bash
   cp deploy/env.example deploy/.env
   stat -c '%g' /var/run/docker.sock   # the value of DOCKER_GID
   ```

4. Invite yourself (next section).

5. Start the services.

   ```bash
   cd deploy
   docker compose up -d
   docker compose logs -f shinyproxy
   ```

To try the server before you have a provider, switch `deploy/application.yml` to the commented
`simple` sign-in. ShinyProxy keeps those passwords as plain text, so use it for your own trial only.

## Invite someone

1. Add their email address under `access-users` in `deploy/application.yml`. Keep this list: without
   it, **every account of the provider can sign in**.

2. Create their project folder. The app runs as user 1000. If the folder is missing, Docker creates
   it owned by root, and saving a project fails.

   ```bash
   sudo mkdir -p /srv/voxelmesh/users/someone@example.com
   sudo chown 1000:1000 /srv/voxelmesh/users/someone@example.com
   ```

3. Restart ShinyProxy. This ends the sessions that are open, so pick a quiet time.

   ```bash
   docker compose restart shinyproxy
   ```

To remove someone, delete their line and restart. Their folder stays until you delete it.

## Check after installing

No test has covered these on a real server. `deploy/check_hosting.py` tries them in CI; run it
there only, because the trial settings it writes hold a public password.

- [ ] The page opens over HTTPS after sign-in, and a mesh can be generated and downloaded.
- [ ] Two people in two browsers see only their own model and projects.
- [ ] A saved project is still there after closing the tab and opening the app again.
- [ ] A large upload works. The app accepts up to 1 GB; a proxy in front of it may allow less.
- [ ] Cancel stops a long mesh.
- [ ] A mesh that needs more memory than the container has shows a message, and the page still
      works.
- [ ] About two minutes after the tab is closed, `docker ps` no longer lists the container.

## Limits and settings

| Setting | Where | Value |
|---|---|---|
| People at once | `max-total-instances` | 4 |
| Memory and cores of each person | `container-memory-limit`, `container-cpu-limit` | 8 GB, 8 |
| Idle stop after the tab is closed | `heartbeat-timeout` | 2 minutes |
| Longest session | `default-proxy-max-lifetime` | 12 hours |
| Longest meshing or import job | `VOXELMESH_TIME_LIMIT` in `deploy/Dockerfile` | 15 minutes |

The first four are in `deploy/application.yml`. Size the server for people at once times their
limits, or lower the limits.

## Update

```bash
git pull
docker build -f deploy/Dockerfile -t voxelmesh:latest .
```

New sessions use the new image; open ones keep the old one until they end. To update ShinyProxy or
Caddy, change the version in `deploy/docker-compose.yml` and run `docker compose up -d`.

## Back up

Copy `/srv/voxelmesh/users` (the projects), `deploy/.env` and `deploy/application.yml`. Uploads
and meshes that were not saved in a project live only inside a container and are gone when it stops.

## Security notes

- ShinyProxy uses the Docker socket. Whoever controls ShinyProxy controls the server, so keep the
  server for this service and keep the images up to date.
- The app has no sign-in of its own. Do not publish its port 8080; only ShinyProxy should reach it.
- All containers share one Docker network. A container that an attacker took over, for example
  through a flaw in the CAD reader, could reach the other containers on it. That is acceptable for
  people you know, not for public sign-up.
