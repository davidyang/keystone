# Keystone for Home Assistant OS

## Requirements

- Home Assistant OS on 64-bit x86 (`amd64`) or ARM (`aarch64`), and UniFi Protect 7.3 or later.
- Put the Home Assistant OS host and Protect console on the same LAN for automatic discovery, or follow [Adopting across VLANs](#adopting-across-vlans) if they are on different VLANs. Use a stable IPv4 address for both, such as a DHCP reservation. A VM needs a bridged LAN adapter for discovery.
- For the full feature set, start with 4 CPU cores, 8 GB of RAM and 16 GB of free space on the Home Assistant OS data disk. Actual usage depends on camera activity and your other apps. The image, downloaded models, search database and backups all use that disk. The default `balanced` memory profile uses `int8` search models to reduce memory use. On a smaller host, choose `lite` and turn off any [features you do not use](#feature-switches). The included models run on the CPU unless Keystone finds a [supported Intel GPU](#hardware-acceleration).
- The host needs internet access to download the container image and fetch models as features initialize or are used. Speech-to-Text, face recognition, Enhance Face, plate recognition and AI Port detections add model downloads on top of the search models. Keystone includes PostgreSQL with pgvector.

### Home Assistant Green and 4 GB ARM hosts

Home Assistant Green has 4 GB of RAM, a quad-core ARM (`aarch64`) CPU without a supported GPU, and 32 GB of eMMC storage shared with Home Assistant OS, other apps and backups. Before starting Keystone for the first time, open **Configuration** and adjust these defaults:

- Set **Memory profile** (`memory_profile`) to `lite`. It uses `int8` search models, unloads the search text encoder after five idle minutes, and uses the lighter AI Port detector.
- Turn off any [feature switches](#feature-switches) you do not need before starting. All five start on; turning off unused ones saves RAM and avoids downloading extra models onto the 32 GB eMMC.
- Leave **Backfill older events** off at first. Historical indexing runs on CPU and can keep a small ARM host busy for hours.
- For event descriptions, point **Vision provider** at a separate Ollama or OpenAI-compatible server or a hosted API, or leave **Vision endpoint** blank to run Find Anything search without descriptions. The built-in `openvino` vision provider is `amd64`-only.
- Watch free space on the data disk: the container image, downloaded models, PostgreSQL search database and Home Assistant backups all share it.

Cross-VLAN adoption, `keystone` CLI commands and advanced `/data/config.yaml` edits work the same on Home Assistant Green as on any other Home Assistant OS host; see [Adopting across VLANs](#adopting-across-vlans) and [Advanced settings](#advanced-settings) below.

## Install and adopt

1. In Home Assistant, go to **Settings → Apps → Install app → ⋮ → Repositories** and add `https://github.com/seeARMS/keystone`.
2. Select **Keystone → Install**. Open **Configuration**, enter the Protect console's IPv4 address, and review the [feature switches](#feature-switches) before starting. Keep the vision URL blank with the default Ollama provider to skip event descriptions. Save your changes.
3. Start Keystone from **Info** and watch the **Log** tab for startup and model downloads. In **UniFi Protect → UniFi Devices**, find the **AI Key** at your Home Assistant OS host's IP and select **Adopt**. Initial credentials are `ubnt` / `ubnt` if prompted. Protect rotates them during adoption.
4. In Protect, enable **Settings → Intelligence → Basic Understanding** *(Protect 7.3: Basic Object Recognition)* and Smart Detections on the camera you want to search. On Protect 7.4+, **Basic Understanding** bundles Object Indexing, AI Summary, and Speech to Text in one card and can appear **On (All)** right after adoption while AI Summary and Speech to Text are still off underneath — toggle **Basic Understanding** **Off**, then back **On**, and click **Apply Changes** (or switch to **Selected Only** to pick features per camera). Trigger a new smart detection, then search for it with **Find Anything**. The first query may take longer while the text model loads. Older events are outside this initial test because [backfill](#backfill-older-events) is off by default.

To check Keystone's status, select **Open Web UI** on the app's **Info** tab, or turn on **Show in sidebar** there. The dashboard opens inside Home Assistant through Ingress, so it uses your Home Assistant login and also works remotely. It is not published on a LAN port, so `http://<host-ip>:8088` does not open it.

If you use Home Assistant Container, run Keystone separately using [Docker Compose](https://github.com/seeARMS/keystone#docker-compose).

## Configuration

| Option | What to enter |
| --- | --- |
| `controller_ip` | Required. Enter Protect's IPv4 address, for example `192.0.2.10`. |
| `memory_profile` | `balanced` (default) uses `int8` search models. `full` uses full-precision search models, which need about 1.5 GB more RAM; consider it on x86 hosts with spare memory. `lite` uses a smaller AI Port detector and lower analysis resolution to reduce memory and CPU use, with a possible drop in detection accuracy. It also unloads the search text model after five idle minutes. |
| `embeddings_model` | `openai-vit-l-14` (default) keeps existing Keystone search vectors compatible. Choose `laion-vit-l-14` for a Built-in AI Controller. It uses `fp32` with every memory profile. Switching models changes which vectors match new queries. See [Find Anything with a Built-in AI Controller](https://github.com/seeARMS/keystone#find-anything-with-a-built-in-ai-controller). |
| `vision_provider` | Defaults to `ollama`. Other choices are `openai-compatible`, `openai`, `anthropic`, `openvino`, and `disabled`. `openvino` runs a built-in caption model inside Keystone (amd64 only; Intel GPU when present, otherwise CPU) and needs no endpoint or key. |
| `vision_base_url` | Required for Ollama or a compatible server when using descriptions. For Ollama, use its server URL, for example `http://192.0.2.20:11434`. For an OpenAI-compatible server, use its API base, for example `http://192.0.2.20:1234/v1`. Hosted OpenAI and Anthropic use their public endpoints when this is blank. |
| `vision_model` | A vision-capable model served by the endpoint. Ollama defaults to `qwen3.5:9b`. Enter the exact model ID for other providers when enabling descriptions. With `openvino`, choose `qwen3-vl-2b` (1.8 GB), `qwen3-vl-4b` (3.1 GB, default) or `qwen3-vl-8b` (5.5 GB); the model downloads once on first use and is kept in the app's data folder. |
| `vision_api_key` | Required for OpenAI and Anthropic. For an authenticated local endpoint, choose `openai-compatible` and enter its bearer token. |

Except with `openvino`, run or host the vision model separately and ensure its endpoint is reachable from Home Assistant OS. After saving a vision configuration and restarting Keystone, enable **AI Summary** in **Protect → Settings → Intelligence** (on Protect 7.4+, toggle **Basic Understanding** **Off → On** and click **Apply Changes**, or turn on the **AI Summary** icon under **Selected Only**). Open an event and click the **NeXT AI Summary** icon in the player toolbar to view saved descriptions. Search remains local regardless of which vision provider you choose. Event descriptions send selected frames to the configured vision endpoint.

Settings not shown on the **Configuration** tab — such as `vision.caption_object_types` (limit automatic descriptions by detected object type) or `vision.allowed_cameras` (limit which cameras generate descriptions and on-demand AI Summaries) — can be set in `/data/config.yaml`. See [Advanced settings](#advanced-settings) and [Event descriptions](https://github.com/seeARMS/keystone#event-descriptions-ollama-lm-studio-omlx-openai-anthropic).

### Feature switches

All five switches start on. Change them on Keystone's **Configuration** tab, select **Save**, and restart the app to apply your changes. The switches make the features available to Protect. Turning on **AI Port** starts a second discoverable device. Adopt it separately in Protect and choose which cameras to pair with it.

| Switch | Protect setup |
| --- | --- |
| **Speech-to-Text** (`speech_to_text`) | Enable **Settings → Intelligence → Basic Understanding** *(7.4+: toggle Off → On and Apply Changes, or enable the **Speech to Text** icon under **Selected Only**; 7.3: Speech-to-Text)* and turn on **Speech** audio detection for cameras with microphones. |
| **License Plate Recognition** (`license_plate_recognition`) | On G4/G5 cameras, enable **Legacy Camera Enhancement → License Plate Recognition**. For cameras paired to the AI Port, enable **License Plate** smart detection. |
| **Enhance Face** (`enhance_face`) | Select **Enhance** on a face crop in Protect. |
| **Face Recognition** (`face_recognition`) | On G4/G5 cameras, enable **Legacy Camera Enhancement → Face Recognition**. For cameras paired to the AI Port, enable **Face** smart detection. |
| **AI Port** (`ai_port`) | Adopt **AI Port** in **UniFi Devices** at the Home Assistant OS host's IP, pair your ONVIF cameras, then choose their smart detections in Protect. |

### Backfill older events

Find Anything only finds events that Keystone has indexed. To also index events recorded before adoption, turn on **Backfill older events** (`backfill_older_events`) on the **Configuration** tab, select **Save**, and restart the app. Backfill needs Protect 7.3.74 or later. Protect then sends older events in batches, and Keystone indexes new events first. A large recording history can take hours. The dashboard's **Find Anything** card shows the progress.

### Hardware acceleration

The app can use the Home Assistant OS host's GPU without any configuration. On `amd64`, it builds from Keystone's Intel image. With an Intel GPU such as an N100, Keystone runs supported models with OpenVINO and decodes AI Port video with VA-API. With an AMD GPU, Keystone decodes AI Port video with VA-API and runs the models on the CPU. On `aarch64`, and on hosts without a GPU, everything runs on the CPU.

To check what Keystone uses, open the dashboard and select the badge at the top right, for example **CPU** or **OpenVINO · GPU**. It lists the detected hardware, the provider for each model and the video decode backend. After an update that turns on the GPU, the first start can take longer while OpenVINO compiles the models. Keystone keeps the compiled models in the app's data for later starts.

**Face Recognition model terms.** Keystone downloads pretrained InsightFace weights at runtime. The weights are licensed for non-commercial research only. If your use falls outside those terms, turn off **Face Recognition** before starting the app or obtain the appropriate rights. [InsightFace model license](https://github.com/deepinsight/insightface#license)

### Advanced settings

On first start, Keystone writes a full sample configuration to `/data/config.yaml` inside the app's persistent data directory. Every option shown on the **Configuration** tab overrides the matching field in `/data/config.yaml` on startup. Options that are not on the **Configuration** tab — such as `device.discovery_controller_port`, `vision.allowed_cameras`, `vision.caption_object_types`, per-camera `cameras:` hints, `vehicles:` plate labels, or `notifier:` webhooks/MQTT — are read from `/data/config.yaml` and preserved across restarts and updates.

To edit `/data/config.yaml` on Home Assistant OS:

1. Install the **Advanced SSH & Web Terminal** community app (the basic Terminal & SSH app does not expose `docker`), turn **Protection mode** **Off** on its **Info** tab, restart that terminal app and open it.
2. Copy the file out of the running Keystone container, edit it, copy it back and restore permissions (Keystone's slim container does not include `nano` or `vi`):

   ```bash
   container=$(docker ps --filter name=keystone --format '{{.Names}}')
   echo "$container"   # confirm one container name, e.g. addon_b38078ff_keystone
   docker cp "$container:/data/config.yaml" /tmp/keystone-config.yaml
   nano /tmp/keystone-config.yaml
   docker cp /tmp/keystone-config.yaml "$container:/data/config.yaml"
   docker exec "$container" sh -c 'chown root:keystone /data/config.yaml && chmod 0640 /data/config.yaml'
   rm /tmp/keystone-config.yaml
   ```

3. Restart Keystone from **Settings → Apps → Keystone → Info**, then turn **Protection mode** back **On** in **Advanced SSH & Web Terminal** and restart it.

## Host ports and troubleshooting

The app shares the Home Assistant OS host's network so Protect can discover it by LAN broadcast and connect back at the same IP. Home Assistant Core and other apps share these host ports. Free any conflicting port or run Keystone on a dedicated LAN IP using a [separate deployment](https://github.com/seeARMS/keystone#kubernetes--dedicated-ip-deployments).

| Direction | Port | Purpose |
| --- | --- | --- |
| Protect ↔ Home Assistant OS | `10001/UDP` | LAN discovery |
| Home Assistant OS → Protect | `<Protect ephemeral port>/UDP` | Optional unicast cross-VLAN discovery (`keystone announce` / `device.discovery_controller_port`, initial adoption only) |
| Protect → Home Assistant OS | `8080/TCP` | AI Key adoption and management over HTTPS |
| Protect → Home Assistant OS | `5432/TCP` | Find Anything's PostgreSQL connection over TLS, restricted to `controller_ip` |
| Protect → Home Assistant OS | `443/TCP` | AI Port adoption and management over HTTPS, when **AI Port** is on |
| Home Assistant OS → Protect | `7442–7444/TCP` | Protect control, search and media connections |
| Home Assistant OS → Protect | `7550–7551/TCP` | AI Port video ingest, when **AI Port** is on |
| Home Assistant OS → Protect | `7447/TCP` | Restreaming UniFi cameras paired to the AI Port |
| Home Assistant Ingress → Keystone | A free TCP port in `62000–65500` that Supervisor assigns, on `172.30.32.1` | Keystone status dashboard, reachable only through Home Assistant |

UniFi Protect always connects to the AI Key on `8080/TCP` and to the AI Port on `443/TCP`, so Keystone can't move them, and Home Assistant's port mapping doesn't apply to apps that share the host's network. If another app uses `8080/TCP`, move that app instead: open it in **Settings** → **Apps**, change the host port for `8080/tcp` in its **Network** section (for example to `8081`), restart it, then start Keystone. If that app also shares the host's network and can't change its port, run Keystone on a dedicated LAN IP.

Home Assistant's usual web port is `8123/TCP`. If a reverse proxy app such as **NGINX Home Assistant SSL proxy** or **Nginx Proxy Manager** uses `443/TCP`, move it the same way: change its host port for `443/tcp` (for example to `8443`), restart it, then start Keystone. To keep remote access on port `443`, change your router's port forward to send external port `443` to the new port. Devices that connect to the proxy directly on your LAN, not through the router, must use the new port. If the service on `443/TCP` can't move, turn off **AI Port** in Keystone's configuration and restart the app, or run Keystone on a dedicated LAN IP. The status dashboard listens on Supervisor's internal `172.30.32.1` address, on the port Supervisor assigned, and only answers Home Assistant's Ingress proxy. If Keystone can't read that port from Supervisor, it logs `Dashboard off` and keeps running without the dashboard.

- **The app fails to start:** Open its **Log** tab and check the configuration error or the specific port that failed to bind. A PostgreSQL app listening on `5432/TCP` or another app on `8080/TCP` can prevent startup. Move the other app's port as described above; changing Keystone's ports breaks adoption.
  If fetching Protect's TLS certificate times out, check `controller_ip` and verify the firewall allows `7442/TCP` from Home Assistant OS to Protect. When Protect runs on a UniFi gateway across VLANs, add a rule targeting the **Gateway** zone (**LAN Local** on older UniFi setups) alongside any inter-VLAN rules.
- **Protect cannot discover Keystone:** Confirm both hosts share a broadcast domain and UDP `10001` is available. On a separate VLAN, UniFi Protect will not show an unadopted AI Key until discovery reaches it — follow [Adopting across VLANs](#adopting-across-vlans) below. Preserve the Protect console's real source IP for PostgreSQL access.
- **Protect adopts Keystone but Find Anything returns no results:** Check the app log for model download or search connection errors. Confirm the console can reach `5432/TCP`, Basic Understanding (Basic Object Recognition) is enabled, and the camera has generated a new smart detection since adoption.

### Adopting across VLANs

UniFi Protect only learns an unadopted AI Key's IP address from UDP `10001` discovery, which does not cross VLAN boundaries on its own. Discovery is only needed **once** for initial adoption — afterward, Keystone reconnects across VLANs over TCP (`7442–7444`).

First start Keystone and verify your firewall allows the TCP ports in the table above (if Protect runs on a UniFi gateway, add a rule targeting the **Gateway** / **LAN Local** zone for `7442–7444/TCP`). Then use either option:

- **Option 1 — UDP `10001` relay (automatic):** Relay UDP `10001` (`233.89.188.1` / broadcast) between Protect's VLAN and Home Assistant's VLAN (for example with `udp-broadcast-relay-redux`). Keystone replies unicast to Protect's ephemeral source port.
- **Option 2 — One-shot unicast announce (no relay needed):**

  1. SSH into your **UniFi Protect console** and find `unifi-protect`'s current ephemeral UDP discovery port (the non-loopback UDP port in the local address column, for example `*:54321` → `54321`; this port changes if `unifi-protect` restarts):

     ```bash
     ss -ulpn | grep unifi-protect
     ```

     Allow UDP traffic from your Home Assistant OS host to Protect on that port (on a UniFi gateway, include the **Gateway** / **LAN Local** zone).

  2. On Home Assistant OS, running `keystone` directly in a terminal returns `unknown command` because the terminal shell runs in its own container, not inside Keystone's container. Open the **Advanced SSH & Web Terminal** community app (the basic Terminal & SSH app does not expose `docker`) with **Protection mode** turned **Off** on its **Info** tab, and restart that terminal app after toggling Protection mode.

  3. Find Keystone's container name and run `keystone announce` inside it. Replace `192.0.2.10` with your Protect console's IPv4 address and `<PROTECT_UDP_PORT>` with the port from step 1. Omit `-e KEYSTONE_AIPORT_ENABLED=true` if you turned **AI Port** off in Configuration:

     ```bash
     container=$(docker ps --filter name=keystone --format '{{.Names}}')
     echo "$container"   # confirm one container name, e.g. addon_b38078ff_keystone
     docker exec -u keystone \
       -e KEYSTONE_CONTROLLER_HOST=192.0.2.10 \
       -e KEYSTONE_AIPORT_ENABLED=true \
       "$container" \
       keystone announce --port <PROTECT_UDP_PORT>
     ```

     `docker exec` does not inherit the options set on Home Assistant's **Configuration** tab — without `-e KEYSTONE_CONTROLLER_HOST`, `keystone announce` falls back to the sample `controller.host` address in `/data/config.yaml` and sends the packet to the wrong address. Confirm that the printed `... to <IP>:<PORT>` line shows your Protect console's IP and UDP port.

  4. Adopt the **AI Key** (and **AI Port**, if enabled) in **UniFi Protect → UniFi Devices**, then turn **Protection mode** back **On** in **Advanced SSH & Web Terminal** and restart it.

If you prefer a config setting over `keystone announce`, add `discovery_controller_port: <PROTECT_UDP_PORT>` under `device:` in `/data/config.yaml` (see [Advanced settings](#advanced-settings)) and restart Keystone; Keystone stops sending unicast announces once all enabled devices are adopted.

> **When Protect also routes Home Assistant's VLAN (UDM / UCG):** A gateway running Protect may connect to Home Assistant from its gateway IP on Home Assistant's VLAN rather than from `controller_ip`. Keystone logs that as `Rejected /api/adopt from unauthorized peer <IP>`, and its bundled PostgreSQL also checks the connecting IP against `controller_ip`. The Home Assistant app does not currently expose `trusted_peers` in its Configuration UI, so if Protect connects from a different source IP than `controller_ip`, place Home Assistant on Protect's VLAN or deploy Keystone on a host where `KEYSTONE_CONTROLLER_TRUSTED_PEERS` can be set (see [Adopting across VLANs](https://github.com/seeARMS/keystone#adopting-across-vlans)).

## Update, back up and verify persistence

Use Home Assistant's app update controls for Keystone. Each app version runs the Keystone release with the same number, so Home Assistant offers an update for every Keystone release. Home Assistant preserves the app's `/data` directory, which includes its configuration, adoption credentials and TLS certificates, bundled search database and downloaded models. Include Keystone in a Home Assistant backup before updating or uninstalling. Home Assistant briefly stops the app while backing it up so the database can be copied consistently.

To check persistence, record an event found by a known query. Restart the app, then repeat the query and confirm the same AI Key is still adopted and the event still appears. Repeat after a Home Assistant app update when a newer version is available.

Report problems in [Keystone's issue tracker](https://github.com/seeARMS/keystone/issues). Keystone is licensed under [Apache 2.0](https://github.com/seeARMS/keystone/blob/main/LICENSE). Website: [keystone.armstr.ng](https://keystone.armstr.ng) · Built by [Colin Armstrong](https://armstr.ng).

Keystone is free. If it's useful to you, you can [support it](https://keystone.armstr.ng/support/) with a tip on Ko-fi or a GitHub sponsorship.
