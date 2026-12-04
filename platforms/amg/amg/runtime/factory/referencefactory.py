class AmgReferenceFactory:
    @classmethod
    def buildTrack(cls, cfg):
        from amg.core.planning.references import EllipseReference, Figure8Reference, HoverReference

        name = cfg.referenceName or "hover"
        center = cfg.track.center
        radius = cfg.track.radius
        period = cfg.track.period
        if name == "hover":
            return HoverReference(center)
        if name == "ellipse":
            return EllipseReference(center, radius, radius, period)
        if name == "figure8":
            return Figure8Reference(center, radius, radius, period)
        raise ValueError("Unknown track reference: {}".format(name))