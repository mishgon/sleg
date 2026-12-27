# Source before running OpenRouter on H200.
export HTTPS_PROXY=http://127.0.0.1:1081 HTTP_PROXY=http://127.0.0.1:1081 https_proxy=http://127.0.0.1:1081 http_proxy=http://127.0.0.1:1081
export NO_PROXY=localhost,127.0.0.1,::1,.2a2i.org,2a2i.org,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16
export no_proxy="$NO_PROXY"
