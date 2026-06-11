#!/usr/bin/env bash

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
log_ok()      { echo -e "${GREEN}[OK]${NC}    $*"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
log_error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; }

check_root() {
    if [[ "$EUID" -ne 0 ]]; then
        log_error "Este script debe ejecutarse como root o con sudo."
        log_error "Ejemplo: sudo bash installer.sh"
        exit 1
    fi
}

check_ubuntu() {
    if [[ ! -f /etc/os-release ]]; then
        log_warn "No se pudo detectar el sistema operativo. Continuando de todas formas..."
        return
    fi
    source /etc/os-release
    if [[ "${ID}" != "ubuntu" ]]; then
        log_warn "Este script está diseñado para Ubuntu (detectado: ${PRETTY_NAME})."
        read -rp "¿Desea continuar de todas formas? [s/N]: " respuesta
        if [[ ! "${respuesta,,}" =~ ^(s|si|y|yes)$ ]]; then
            log_info "Instalación cancelada por el usuario."
            exit 0
        fi
    else
        log_info "Sistema detectado: ${PRETTY_NAME}"
    fi
}

update_apt() {
    log_info "Actualizando lista de paquetes (apt update)..."
    apt-get update -qq
    log_ok "Lista de paquetes actualizada."
}

install_python3() {
    if command -v python3 &>/dev/null; then
        PY_VER=$(python3 --version)
        log_ok "Python3 ya instalado: ${PY_VER}"
    else
        log_info "Instalando python3..."
        apt-get install -y python3
        log_ok "Python3 instalado: $(python3 --version)"
    fi

    if command -v pip3 &>/dev/null; then
        log_ok "pip3 ya está disponible: $(pip3 --version | awk '{print $1, $2}')"
    else
        log_info "Instalando python3-pip..."
        apt-get install -y python3-pip
        log_ok "pip3 instalado."
    fi

    log_info "Instalando python3-venv..."
    apt-get install -y python3-venv
    log_ok "python3-venv instalado."
}

install_pip_package() {
    local pkg="$1"
    log_info "Instalando ${pkg} con pip3..."
    pip3 install --break-system-packages --quiet "${pkg}"
    log_ok "${pkg} instalado: $(pip3 show "${pkg}" | grep Version)"
}

install_system_dependencies() {
    log_info "Instalando dependencias del sistema para matplotlib..."
    apt-get install -y --no-install-recommends \
        libfreetype6-dev \
        pkg-config \
        libpng-dev \
        2>/dev/null || true
    log_ok "Dependencias del sistema listas."
}

verify_installation() {
    log_info "Verificando instalación..."
    python3 - <<'PYCHECK'
import sys

print(f"  Python  : {sys.version.split()[0]}")

try:
    import numpy as np
    print(f"  numpy   : {np.__version__}")
except ImportError:
    print("  numpy   : ERROR — no se pudo importar")
    sys.exit(1)

try:
    import matplotlib
    print(f"  matplotlib: {matplotlib.__version__}")
except ImportError:
    print("  matplotlib: ERROR — no se pudo importar")
    sys.exit(1)

print()
print("  Prueba rápida numpy   : ", np.array([1, 2, 3]).sum())
print("  Backend matplotlib    : ", matplotlib.get_backend())
PYCHECK

    log_ok "Verificación completada con éxito."
}

print_summary() {
    echo
    echo -e "${GREEN}╔══════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║        Instalación finalizada con éxito      ║${NC}"
    echo -e "${GREEN}╚══════════════════════════════════════════════╝${NC}"
    echo
    echo -e "  ${BLUE}python3${NC}     → $(command -v python3)"
    echo -e "  ${BLUE}pip3${NC}        → $(command -v pip3)"
    echo -e "  ${BLUE}numpy${NC}       → $(pip3 show numpy 2>/dev/null | awk '/Version/{print $2}')"
    echo -e "  ${BLUE}matplotlib${NC}  → $(pip3 show matplotlib 2>/dev/null | awk '/Version/{print $2}')"
    echo
    echo -e "  Empieza con: ${YELLOW}python3 -c \"import numpy, matplotlib; print('listo!')\"${NC}"
    echo
}

main() {
    echo
    echo -e "${BLUE}=============================================${NC}"
    echo -e "${BLUE}  Instalador: Python3 + numpy + matplotlib  ${NC}"
    echo -e "${BLUE}=============================================${NC}"
    echo

    check_root
    check_ubuntu
    update_apt
    install_python3
    install_system_dependencies
    install_pip_package "numpy"
    install_pip_package "matplotlib"
    verify_installation
    print_summary
}

main "$@"
