use super::KeepModelColdOptions;

fn arguments(words: &[&str]) -> Vec<String> {
    words.iter().map(|word| (*word).to_owned()).collect()
}

#[test]
fn should_read_the_model_and_default_to_two_minutes() {
    assert_eq!(
        KeepModelColdOptions::parse(&arguments(&["Some-Model"])),
        Ok(KeepModelColdOptions {
            model_id: "Some-Model".to_owned(),
            cold_seconds: 120
        })
    );
    assert_eq!(
        KeepModelColdOptions::parse(&arguments(&["--seconds", "1", "Some-Model"]))
            .map(|options| options.cold_seconds),
        Ok(1)
    );
}

#[test]
fn should_refuse_a_missing_model_a_zero_or_unreadable_duration_and_a_second_model() {
    assert!(KeepModelColdOptions::parse(&arguments(&[])).is_err());
    assert!(KeepModelColdOptions::parse(&arguments(&["Some-Model", "--seconds"])).is_err());
    assert!(KeepModelColdOptions::parse(&arguments(&["Some-Model", "--seconds", "0"])).is_err());
    assert!(KeepModelColdOptions::parse(&arguments(&["Some-Model", "--seconds", "soon"])).is_err());
    assert!(KeepModelColdOptions::parse(&arguments(&["Some-Model", "Other-Model"])).is_err());
    assert!(KeepModelColdOptions::parse(&arguments(&["Some-Model", "--rounds", "3"])).is_err());
}
