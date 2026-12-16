. (Join-Path $PSScriptRoot '..\scripts\network.ps1')

Describe 'Get-LanIPv4Address' {
    It 'returns the first usable IPv4 address and skips loopback and link-local addresses' {
        Mock Get-NetIPAddress {
            @(
                [pscustomobject]@{ IPAddress = '127.0.0.1' }
                [pscustomobject]@{ IPAddress = '169.254.20.10' }
                [pscustomobject]@{ IPAddress = '192.168.1.42' }
                [pscustomobject]@{ IPAddress = '192.168.1.43' }
            )
        }

        $result = Get-LanIPv4Address
        $result | Should Be '192.168.1.42'
    }

    It 'returns no address if Windows cannot provide network information' {
        Mock Get-NetIPAddress { throw 'CIM access denied' }

        $result = Get-LanIPv4Address
        $result | Should Be $null
    }

    It 'returns no address when only loopback and link-local addresses exist' {
        Mock Get-NetIPAddress {
            @(
                [pscustomobject]@{ IPAddress = '127.0.0.1' }
                [pscustomobject]@{ IPAddress = '169.254.20.10' }
            )
        }

        $result = Get-LanIPv4Address
        $result | Should Be $null
    }
}
