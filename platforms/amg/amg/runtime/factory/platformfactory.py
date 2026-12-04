class AmgPlatformFactory:
    @classmethod
    def build(cls, cfg, uam):
        from amg.platform.px4_rotor_backend import Px4RotorBackend

        hardware = cfg.hardware.build()
        allocation = hardware.buildAllocation(reversible=cfg.platform.reversible)
        mode = cfg.platform.mode

        if mode == "local":
            return Px4RotorBackend(uam, allocation, transport=None, hil=None)

        if mode == "hil":
            from amg.platform.px4_hil_bridge import Px4HilBridge
            from amg.platform.px4_udp_transport import UdpPx4Transport

            transport = UdpPx4Transport(
                recvPort=cfg.platform.motorPort,
                sendPort=cfg.platform.setpointPort,
                recvHost=cfg.platform.udpHost,
                sendHost=cfg.platform.udpHost,
                motorTimeout=cfg.platform.motorTimeout,
            )
            hil = Px4HilBridge(
                px4BuildDir=cfg.platform.px4BuildDir,
                airframe=cfg.platform.airframe,
                hilPort=cfg.platform.hilPort,
                gcsPort=cfg.platform.gcsPort,
                originLat=cfg.platform.originLat,
                originLon=cfg.platform.originLon,
                originAlt=cfg.platform.originAlt,
                sensorConfig=cfg.sensors.asDict(),
                logPath=cfg.layout.logPath("px4_hil.log"),
                armDelay=cfg.platform.armDelay,
                autolaunch=cfg.platform.autolaunch,
            )
            hil.start()
            return Px4RotorBackend(uam, allocation, transport=transport, hil=hil)

        raise ValueError("Unknown platform mode: {}".format(mode))

    @classmethod
    def teardown(cls, backend):
        transport = getattr(backend, "transport", None)
        if transport is not None and hasattr(transport, "close"):
            try:
                transport.close()
            except Exception:
                pass
        hil = getattr(backend, "hil", None)
        if hil is not None and hasattr(hil, "stop"):
            try:
                hil.stop()
            except Exception:
                pass