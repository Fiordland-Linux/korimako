pub mod art;
pub mod discord;
pub mod dl;
pub mod faces;
pub mod fresh;
pub mod google;
pub mod lastfm;
pub mod library;
pub mod lyrics;
pub mod matching;
pub mod media;
pub mod model;
#[cfg(unix)]
pub mod mpris;
#[cfg(windows)]
#[path = "smtc.rs"]
pub mod mpris;
pub mod net;
pub mod proxy;
pub mod reco;
pub mod secret;
pub mod spotify;
pub mod tools;
pub mod update;
pub mod viz;
pub mod warp;
pub mod yt;
