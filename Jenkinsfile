#!groovy
@Library('katsdpjenkins@install_pinned_ng') _
katsdp.killOldJobs()
katsdp.setDependencies([
    'ska-sa/katsdpsigproc/install_pinned_ng',
    'ska-sa/katpoint/master',
    'ska-sa/katsdpservices/master',
    'ska-sa/katsdptelstate/master',
    'ska-sa/katsdpdockerbase/install_pinned_ng'])
katsdp.standardBuild(cuda: true,
                     katsdpdockerbase_ref: 'refs/heads/install_pinned_ng')
katsdp.mail('sdpdev+katcbfsim@ska.ac.za')
