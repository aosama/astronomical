// Registers the running Astronomical app as a Pi provider for one session.
//
// `astronomical launch pi` writes this file to a temporary folder, loads it
// with `pi -e`, and passes the provider settings in ASTRONOMICAL_PI_PROVIDER
// as JSON. An extension is used instead of `models.json` because Pi reads
// that file only from its configuration folder: pointing Pi at another folder
// would also hide the person's settings, sign-ins, extensions and sessions,
// and editing the file would change their setup for every later session.
export default function registerAstronomicalProvider(pi) {
  const providerSettingsText = process.env.ASTRONOMICAL_PI_PROVIDER;
  if (!providerSettingsText) {
    return;
  }
  const providerSettings = JSON.parse(providerSettingsText);
  pi.registerProvider(providerSettings.id, providerSettings.config);
}
