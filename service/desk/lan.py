"""Optional stand team listener. The operator stays on loopback."""
import ipaddress
import ssl
from http.server import ThreadingHTTPServer


def interface(value):
    lan = ipaddress.IPv4Interface(value)
    if (not any(lan.network.subnet_of(ipaddress.IPv4Network(block))
                for block in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
            or lan.network.prefixlen < 16
            or lan.ip in (lan.network.network_address, lan.network.broadcast_address)):
        raise ValueError("Use a private LAN address with an explicit subnet prefix")
    return lan


class TeamHTTPS(ThreadingHTTPServer):
    def __init__(self, lan, port, handler, cert, key):
        self.network = lan.network
        self.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.tls.minimum_version = ssl.TLSVersion.TLSv1_2
        self.tls.load_cert_chain(cert, key)
        super().__init__((str(lan.ip), port), handler)

    def verify_request(self, request, address):
        return ipaddress.IPv4Address(address[0]) in self.network

    def finish_request(self, request, client_address):
        # TLS negotiation runs on the request thread, never the accept loop.
        request.settimeout(8)
        try:
            with self.tls.wrap_socket(request, server_side=True) as conn:
                super().finish_request(conn, client_address)
        except (ssl.SSLError, ConnectionError, TimeoutError):
            pass
