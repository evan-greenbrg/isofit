from isofit.surface.components.base import Rho, SurfaceComponent
from isofit.surface.components.glint import GlintComponent
from isofit.surface.components.reflectance import ReflectanceComponent

COMPONENTS = {
    component.name: component for component in (ReflectanceComponent, GlintComponent)
}
